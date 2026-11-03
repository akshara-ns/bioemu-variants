"""
Validation of the Track A features on synthetic ensembles whose mechanism is
known by construction.

The test that matters: when exactly one segment is destabilized, does the
feature set point at THAT segment? A mechanism claim is only worth making if
the feature localizes correctly, and a feature that merely reports "something
changed" cannot support the case-study figures Track A promises.

Checks:
  1. LOCALIZATION   Destabilize one segment; the reported worst segment must
                    be it, and neighbouring segments must respond less.
  2. DOSE RESPONSE  Increasing the perturbation must increase the reported
                    local unfolding of that segment.
  3. SPECIFICITY    An unperturbed mutant must report near-zero change
                    everywhere, with no segment singled out.
  4. SITE OPENING   Burying versus exposing a site must move the site contact
                    feature in the expected direction.
"""

from __future__ import annotations

import numpy as np

from ensemble_distance import Ensemble, ProteinProjector
from ensemble_features import (
    StateModel,
    WildTypeReference,
    native_contacts,
    segments_from_dssp,
    variant_features,
)

N_RES = 48
N_FRAMES = 250
SEED = 7
# three helices separated by loops; segment H2 is the one we will attack
SS = "C" + "H" * 12 + "CCC" + "H" * 12 + "CCC" + "H" * 12 + "CCCCC"


def scaffold(n_res: int = N_RES) -> np.ndarray:
    """Three compact helical hairpins so native contacts actually exist."""
    t = np.arange(n_res)
    x = 0.55 * np.cos(0.9 * t)
    y = 0.55 * np.sin(0.9 * t)
    # fold back inside the loops (residues 14 and 31), never inside a helix:
    # a hinge running through a segment makes it floppy for reasons that
    # have nothing to do with the perturbation under test
    z = 0.12 * t - 0.9 * ((t >= 14).astype(float) + (t >= 31).astype(float))
    return np.column_stack([x, y, z])


def synth(
    vid: str,
    seed: int,
    jitter: float = 0.025,
    attack: tuple | None = None,
    site: tuple | None = None,
    n_frames: int = N_FRAMES,
) -> Ensemble:
    """
    attack = (start, end, amplitude): that span gets extra displacement and
             extra noise, i.e. it locally comes apart.
    site   = (index, radial_shift): one residue pushed out from or into the
             core, to exercise the burial feature.
    """
    rng = np.random.default_rng(seed)
    ref = scaffold()
    xyz = ref[None] + rng.normal(scale=jitter, size=(n_frames, N_RES, 3))
    if attack:
        s, e, amp = attack
        xyz[:, s:e, :] += rng.normal(scale=amp, size=(n_frames, e - s, 3))
        xyz[:, s:e, 0] += amp
    if site:
        i, shift = site
        # move the residue along its own radial direction from the chain
        # axis, so a negative shift genuinely buries it and a positive one
        # genuinely exposes it. A fixed-direction shift would bury some
        # residues and expose others depending on where they sit.
        radial = ref[i, :2] / (np.linalg.norm(ref[i, :2]) + 1e-12)
        xyz[:, i, :2] += shift * radial
    return Ensemble(vid, xyz, np.ones(n_frames, bool), np.arange(N_RES))


_REF_CACHE = {}


def _ref(wt, native, segs):
    """Build the wild-type reference once and reuse it across checks."""
    key = id(wt)
    if key not in _REF_CACHE:
        _REF_CACHE[key] = WildTypeReference(wt, native, segs)
    return _REF_CACHE[key]


def _pop(proj, states, wt):
    return np.mean([states.populations(proj, e) for e in wt], axis=0)


def setup():
    wt = [synth(f"WT_r{i}", SEED + i) for i in range(1, 6)]
    native = native_contacts(wt)
    segs = segments_from_dssp(SS)
    proj = ProteinProjector().fit(wt)
    states = StateModel().fit(proj, wt)
    return wt, native, segs, proj, states


def main() -> None:
    wt, native, segs, proj, states = setup()
    print(f"segments from DSSP: {[s[0] for s in segs]}")
    print(f"native contacts: {int(native.sum() // 2)} pairs\n")

    print("=" * 72)
    print("1 & 2. LOCALIZATION AND DOSE RESPONSE  (H2 destabilized)")
    print("=" * 72)
    target = [s for s in segs if s[0] == "H2"][0]
    print(f"  attacking {target[0]} = residues {target[1]}-{target[2]}\n")
    print(f"  {'amp':>6} {'worst':>7} {'by':>13} {'H1 dq':>8} {'H2 dq':>8}"
          f" {'H3 dq':>8} {'H2 dunf':>9} {'delta_q':>9}")
    prev = -1.0
    monotone = True
    for amp in [0.00, 0.05, 0.10, 0.20, 0.35]:
        mut = synth("MUT", SEED + 99, attack=(target[1], target[2], amp) if amp else None)
        f = variant_features(mut, _ref(wt, native, segs), proj, states,
                             _pop(proj, states, wt))
        h2 = f.get("seg_H2_dunf", 0.0)
        print(
            f"  {amp:>6.2f} {f['worst_segment'] or '-':>7}"
            f" {f['worst_segment_criterion'] or '-':>13}"
            f" {f.get('seg_H1_dq', 0):>8.3f} {f.get('seg_H2_dq', 0):>8.3f}"
            f" {f.get('seg_H3_dq', 0):>8.3f} {h2:>9.3f} {f['delta_q']:>9.3f}"
        )
        if amp > 0:
            if h2 < prev - 1e-9:
                monotone = False
            prev = h2
    print(f"\n  H2 unfolding increases with amplitude: {monotone}")

    print()
    print("=" * 72)
    print("3. SPECIFICITY  (an unperturbed mutant)")
    print("=" * 72)
    null = synth("NULL", SEED + 500)
    f = variant_features(null, _ref(wt, native, segs), proj, states,
                         _pop(proj, states, wt))
    seg_deltas = {k: v for k, v in f.items() if k.endswith("_dunf")}
    print(f"  delta_q = {f['delta_q']:+.4f}   state_shift = {f['state_shift_jsd']:.4f}")
    print(f"  per-segment unfolding deltas: "
          f"{ {k.replace('seg_', '').replace('_dunf', ''): round(v, 4) for k, v in seg_deltas.items()} }")
    print(f"  worst_segment reported: '{f['worst_segment']}' "
          f"(delta {f['worst_segment_dunf']:.4f})")
    print("\n  Near zero everywhere is the correct answer here.")

    print()
    print("=" * 72)
    print("4. SITE OPENING")
    print("=" * 72)
    print(f"  {'case':>10} {'site contacts':>14} {'wt':>7} {'delta':>8} {'open_frac':>10}")
    for label, shift in [("buried", -0.25), ("unchanged", 0.0), ("exposed", 0.45)]:
        mut = synth("SITE", SEED + 77, site=(24, shift))
        f = variant_features(mut, _ref(wt, native, segs), proj, states,
                             _pop(proj, states, wt), site_index=24)
        print(
            f"  {label:>10} {f['site_contacts_mean']:>14.2f}"
            f" {f['site_contacts_wt']:>7.2f} {f['site_delta_contacts']:>8.2f}"
            f" {f['site_open_frac']:>10.3f}"
        )
    print("\n  Pushing the residue outward must lose contacts and raise open_frac.")


if __name__ == "__main__":
    main()
