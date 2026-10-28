"""
Ensemble distance metrics for the BioEmu Phase 0 gate.

Two distances between a pair of conformational ensembles:

  jsd_cv      Jensen-Shannon divergence over a 2-D histogram of interpretable
              collective variables (radius of gyration, RMSD to reference).
  wass_pca    Sliced Wasserstein distance in a shared low-dimensional subspace
              fitted once per protein on pooled wild-type frames. The subspace
              is PCA on pairwise CA distances, NOT TICA: BioEmu samples are
              independent, so a lag time is undefined and TICA does not apply.
              Named accordingly so the column cannot be misread.

Three invariants hold everywhere in this module. They are the difference
between a real measurement and noise:

  1. SHARED PROJECTION. The subspace is fitted ONCE per protein on pooled
     wild-type frames and reused for every mutant of that protein. Fitting
     per-ensemble would place each ensemble in its own basis, and a distance
     between two different bases means nothing.

  2. EQUAL SAMPLE SIZE. Both JSD and Wasserstein are biased at finite n, and
     the bias grows as n shrinks. Every pair is subsampled to the same n with
     a deterministic seed before any distance is computed. Comparing a 5000
     frame pooled wild type against a 1000 frame mutant would manufacture a
     difference that is pure sample-size artifact.

  3. MATCHED PAIRING. A mutant is compared against each wild-type repeat
     separately and the results averaged, so a mutant-vs-wild-type distance and
     a wild-type-vs-wild-type null distance are both built from 1-vs-1
     comparisons at identical n.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance

# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------

JSD_BINS = None         # None selects bin count from sample size (see _n_bins)
JSD_TARGET_PER_BIN = 20 # mean occupancy per 2-D bin; drives the adaptive rule
JSD_MIN_BINS = 5        # floor on bins per axis
JSD_MAX_BINS = 25       # ceiling on bins per axis
JSD_SMOOTH = 1e-9       # additive smoothing so empty bins do not break the log
N_COMPONENTS = 4        # retained components of the shared subspace
N_SLICES = 200          # random projections for the sliced Wasserstein estimate
SUBSAMPLE_SEED = 0      # deterministic subsampling
FIT_MAX_FRAMES = 2000   # frames used to fit the shared subspace

__all__ = [
    "Ensemble",
    "load_ensemble",
    "ProteinProjector",
    "jsd_cv",
    "wass_pca",
    "physical_fraction",
    "prepare_ensemble",
    "pair_distances",
]


# --------------------------------------------------------------------------
# ensemble container and loading
# --------------------------------------------------------------------------

@dataclass
class Ensemble:
    """Coordinates plus the per-frame physicality mask for one variant."""

    variant_id: str
    xyz: np.ndarray                 # (n_frames, n_atoms, 3), nanometres
    mask: np.ndarray                # (n_frames,) bool, BioEmu physicality filter
    ca_indices: np.ndarray          # indices of CA atoms within n_atoms
    meta: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return self.xyz.shape[0]

    def filtered(self, apply_mask: bool) -> "Ensemble":
        if not apply_mask:
            return self
        return Ensemble(
            variant_id=self.variant_id,
            xyz=self.xyz[self.mask],
            mask=self.mask[self.mask],
            ca_indices=self.ca_indices,
            meta=self.meta,
        )

    def subsample(self, n: int, seed: int) -> "Ensemble":
        """Deterministic equal-n subsample. See invariant 2."""
        if n > self.n_frames:
            raise ValueError(
                f"{self.variant_id}: asked for {n} frames, only {self.n_frames} available"
            )
        rng = np.random.default_rng(seed)
        idx = rng.choice(self.n_frames, size=n, replace=False)
        idx.sort()
        return Ensemble(
            variant_id=self.variant_id,
            xyz=self.xyz[idx],
            mask=self.mask[idx],
            ca_indices=self.ca_indices,
            meta=self.meta,
        )


def load_ensemble(variant_dir: str, variant_id: str | None = None) -> Ensemble:
    """
    Read one variant folder produced by the sampling pipeline:
      topology.pdb, samples.xtc, physical_mask.npy, status.json

    All frames are kept. Masking is a later, explicit decision so that the
    mask-on and mask-off results can both be reported.
    """
    import mdtraj as md

    variant_id = variant_id or os.path.basename(os.path.normpath(variant_dir))
    top_path = os.path.join(variant_dir, "topology.pdb")
    xtc_path = os.path.join(variant_dir, "samples.xtc")
    mask_path = os.path.join(variant_dir, "physical_mask.npy")

    traj = md.load(xtc_path, top=top_path)
    ca_indices = traj.topology.select("name CA")
    if ca_indices.size == 0:
        raise ValueError(f"{variant_id}: no CA atoms found in topology")

    if os.path.exists(mask_path):
        mask = np.load(mask_path).astype(bool)
        if mask.shape[0] != traj.n_frames:
            raise ValueError(
                f"{variant_id}: mask has {mask.shape[0]} entries "
                f"but trajectory has {traj.n_frames} frames"
            )
    else:
        mask = np.ones(traj.n_frames, dtype=bool)

    meta = {}
    status_path = os.path.join(variant_dir, "status.json")
    if os.path.exists(status_path):
        with open(status_path) as fh:
            meta = json.load(fh)

    return Ensemble(
        variant_id=variant_id,
        xyz=np.asarray(traj.xyz, dtype=np.float64),
        mask=mask,
        ca_indices=np.asarray(ca_indices),
        meta=meta,
    )


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------

def _radius_of_gyration(xyz: np.ndarray) -> np.ndarray:
    """Unweighted Rg over the supplied atoms, one value per frame."""
    centred = xyz - xyz.mean(axis=1, keepdims=True)
    return np.sqrt((centred ** 2).sum(axis=2).mean(axis=1))


def _kabsch_rmsd(xyz: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    RMSD to a reference after optimal superposition, one value per frame.

    Batched: the 3x3 SVDs for every frame are done in one call. A Python loop
    here costs minutes per ensemble at 1000 frames, and this function is on
    the hot path.
    """
    ref_c = ref - ref.mean(axis=0, keepdims=True)
    f_c = xyz - xyz.mean(axis=1, keepdims=True)
    cov = np.einsum("fij,ik->fjk", f_c, ref_c)
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", u, vt)))
    eye = np.broadcast_to(np.eye(3), (len(d), 3, 3)).copy()
    eye[:, 2, 2] = d
    rot = np.einsum("fij,fjk,fkl->fil", u, eye, vt)
    aligned = np.einsum("fij,fjk->fik", f_c, rot)
    return np.sqrt(((aligned - ref_c) ** 2).sum(axis=2).mean(axis=1))


def collective_variables(ens: Ensemble, reference: np.ndarray) -> np.ndarray:
    """(n_frames, 2) array of [Rg, RMSD-to-reference] over CA atoms."""
    ca = ens.xyz[:, ens.ca_indices, :]
    return np.column_stack([_radius_of_gyration(ca), _kabsch_rmsd(ca, reference)])


def pairwise_ca_distances(ens: Ensemble, stride: int = 1) -> np.ndarray:
    """
    (n_frames, n_pairs) internal CA-CA distances. Rotation and translation
    invariant, so no alignment is needed and no alignment artifacts enter.
    """
    ca = ens.xyz[:, ens.ca_indices[::stride], :]
    n = ca.shape[1]
    iu = np.triu_indices(n, k=1)
    d = np.linalg.norm(ca[:, :, None, :] - ca[:, None, :, :], axis=-1)
    return d[:, iu[0], iu[1]]


# --------------------------------------------------------------------------
# shared per-protein projection (invariant 1)
# --------------------------------------------------------------------------

class ProteinProjector:
    """
    A subspace fitted ONCE per protein on pooled wild-type frames, then applied
    unchanged to every ensemble of that protein.

    Note on the choice of method. TICA maximizes autocorrelation at a lag time
    and therefore assumes the input is a time series. BioEmu samples are drawn
    independently and carry no time ordering, so a lag time has no meaning here.
    This class fits PCA on the same pairwise-distance features that a TICA
    analysis would use, which is the well-defined limit of TICA at zero lag.
    The `method` attribute records what was actually fitted, and the metric is
    named wass_pca rather than wass_tica so the output column cannot be
    mistaken for a TICA projection.
    """

    def __init__(self, n_components: int = N_COMPONENTS, stride: int = 1):
        self.n_components = n_components
        self.stride = stride
        self.method = "pca_on_ca_distances"
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.reference_: np.ndarray | None = None

    def fit(self, wt_ensembles: list[Ensemble]) -> "ProteinProjector":
        feats = np.concatenate(
            [pairwise_ca_distances(e, self.stride) for e in wt_ensembles], axis=0
        )
        self.mean_ = feats.mean(axis=0)
        self.scale_ = feats.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0

        # Fit on at most FIT_MAX_FRAMES frames. A full SVD of a
        # 5000 x 13366 matrix (T4L) takes minutes and the leading directions
        # are already determined by a fraction of the frames; the cap keeps
        # the fit deterministic and fast.
        z = (feats - self.mean_) / self.scale_
        if z.shape[0] > FIT_MAX_FRAMES:
            rng = np.random.default_rng(0)
            idx = np.sort(rng.choice(z.shape[0], FIT_MAX_FRAMES, replace=False))
            z = z[idx]

        # Eigen-decomposition of the (n_pairs x n_pairs) covariance is wrong
        # here when n_pairs >> n_frames; use the Gram matrix instead, whose
        # size is n_frames x n_frames, and map its eigenvectors back.
        if z.shape[1] > z.shape[0]:
            gram = z @ z.T
            w, v = np.linalg.eigh(gram)
            order = np.argsort(w)[::-1][: self.n_components]
            comp = (z.T @ v[:, order]).T
            norms = np.linalg.norm(comp, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            self.components_ = comp / norms
        else:
            _, _, vt = np.linalg.svd(z, full_matrices=False)
            self.components_ = vt[: self.n_components]
        first = wt_ensembles[0]
        self.reference_ = first.xyz[0][first.ca_indices]
        return self

    def transform(self, ens: Ensemble) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("projector must be fitted before use")
        feats = pairwise_ca_distances(ens, self.stride)
        z = (feats - self.mean_) / self.scale_
        return z @ self.components_.T


# --------------------------------------------------------------------------
# distances
# --------------------------------------------------------------------------

def _n_bins(n_samples: int, n_dims: int = 2) -> int:
    """
    Bins per axis, chosen so the mean occupancy per bin stays near
    JSD_TARGET_PER_BIN.

    This matters more than it looks. A histogram JSD on a fixed fine grid is
    severely biased upward at finite n: once most bins hold 0 or 1 samples,
    two draws from the SAME distribution share almost no occupied bins and the
    divergence saturates near its maximum of 1 bit. Validation on synthetic
    ensembles showed a null of roughly 0.48 bits at 30 bins per axis with 300
    samples, and non-monotone behaviour across a growing perturbation, both of
    which disappear once the grid is tied to sample size.
    """
    target = max(1.0, n_samples / JSD_TARGET_PER_BIN)
    per_axis = int(round(target ** (1.0 / n_dims)))
    return int(np.clip(per_axis, JSD_MIN_BINS, JSD_MAX_BINS))


def jsd_cv(cv_a: np.ndarray, cv_b: np.ndarray, bins: int | None = JSD_BINS) -> float:
    """
    Jensen-Shannon divergence between two ensembles on a shared 2-D CV grid.
    Returned in bits, so the value is bounded in [0, 1] and 0 means identical.
    Bin edges span the union of both ensembles so the two histograms are
    directly comparable.

    With bins=None the grid is sized from the sample count by _n_bins. Pass an
    explicit integer only to reproduce an earlier run, and then keep the sample
    size identical too, since the two are coupled.
    """
    stacked = np.vstack([cv_a, cv_b])
    if bins is None:
        bins = _n_bins(min(len(cv_a), len(cv_b)), stacked.shape[1])
    edges = [
        np.linspace(stacked[:, d].min(), stacked[:, d].max(), bins + 1)
        for d in range(stacked.shape[1])
    ]
    # guard against a degenerate axis of zero width
    edges = [
        e if e[-1] > e[0] else np.linspace(e[0] - 1e-6, e[0] + 1e-6, bins + 1)
        for e in edges
    ]
    hist_a, _ = np.histogramdd(cv_a, bins=edges)
    hist_b, _ = np.histogramdd(cv_b, bins=edges)
    p = hist_a.ravel() + JSD_SMOOTH
    q = hist_b.ravel() + JSD_SMOOTH
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def wass_pca(
    proj_a: np.ndarray,
    proj_b: np.ndarray,
    n_slices: int = N_SLICES,
    seed: int = 0,
) -> float:
    """
    Sliced Wasserstein-1 distance: the mean 1-D Wasserstein distance over
    random unit-vector projections of the shared subspace. This approximates
    the multivariate optimal-transport distance at a fraction of the cost and
    is stable at the sample sizes we have.

    Units are those of the projected space, which is standardized, so values
    are comparable across proteins only in rough terms. Every reported value
    is interpreted against its own protein's null, never across proteins.
    """
    rng = np.random.default_rng(seed)
    dim = proj_a.shape[1]
    directions = rng.normal(size=(n_slices, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    a_proj = proj_a @ directions.T
    b_proj = proj_b @ directions.T
    vals = [
        wasserstein_distance(a_proj[:, k], b_proj[:, k]) for k in range(n_slices)
    ]
    return float(np.mean(vals))


def physical_fraction(ens: Ensemble) -> float:
    """
    Fraction of frames passing BioEmu's own physicality filter.

    Cheap, one-dimensional, and free of every design choice the distance
    metrics involve. If a destabilizing mutation pushes more frames out of the
    physical region, this moves. Reported alongside the distances as a third
    observable rather than as a distance.
    """
    return float(ens.mask.mean())


# --------------------------------------------------------------------------
# pairing
# --------------------------------------------------------------------------

def prepare_ensemble(
    ens: Ensemble,
    projector: ProteinProjector,
    n_frames: int,
    seed: int = SUBSAMPLE_SEED,
    apply_mask: bool = False,
) -> dict:
    """
    Do the per-ensemble work once: subsample, project, and compute collective
    variables. The result is passed to pair_distances for every pair this
    ensemble takes part in.

    This exists for a reason that cost a wasted cluster run: each ensemble
    takes part in many pairs (every mutant is compared against every wild-type
    repeat), and recomputing its projection and RMSD inside the pair loop
    repeats the most expensive step hundreds of times per protein.
    """
    e = ens.filtered(apply_mask).subsample(n_frames, seed)
    return {
        "variant_id": ens.variant_id,
        "cv": collective_variables(e, projector.reference_),
        "proj": projector.transform(e),
        "n_frames": n_frames,
        "masked": apply_mask,
    }


def pair_distances(prep_a: dict, prep_b: dict) -> dict:
    """
    Both distances for one pair of prepared ensembles. Pure arithmetic on
    cached arrays; all the heavy lifting happened in prepare_ensemble.
    """
    return {
        "id_a": prep_a["variant_id"],
        "id_b": prep_b["variant_id"],
        "n_frames": prep_a["n_frames"],
        "masked": prep_a["masked"],
        "jsd_cv": jsd_cv(prep_a["cv"], prep_b["cv"]),
        "wass_pca": wass_pca(prep_a["proj"], prep_b["proj"]),
    }


def wt_pair_indices(n_repeats: int) -> list[tuple[int, int]]:
    """All unordered wild-type repeat pairs: C(n, 2) null comparisons."""
    return list(itertools.combinations(range(n_repeats), 2))
