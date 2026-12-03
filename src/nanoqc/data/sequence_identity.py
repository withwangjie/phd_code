"""Single Needleman-Wunsch identity kernel shared by every homology gate.

All callers previously carried their own copy of the same alignment:
parasail ``nw_stats_striped_32`` with BLOSUM62, gap open 10 / extend 1,
identity = matches / alignment length (gaps included), evaluated in both
argument orders and symmetrised by ``max``. That kernel now lives here once.

The common length-ratio calculation lives here too. Coverage thresholds,
``a == b`` shortcuts, caching and return types stay in each caller's wrapper,
because they differ on purpose between call sites
(for example ``build_final_pyg_dataset.similarity`` gates on the CDR-H3
threshold, ``run_real_complex_pilot.identity_detail`` returns a record).
"""
from __future__ import annotations

from difflib import SequenceMatcher
try:
    import parasail
except ModuleNotFoundError:  # pragma: no cover - optional on non-Linux hosts
    parasail = None  # type: ignore[assignment]

GAP_OPEN = 10
GAP_EXTEND = 1
SUBDOMAIN_CONTAINMENT_THRESHOLD = 0.50


def length_coverage(a: str, b: str) -> float:
    """Shorter/longer sequence length, or zero when either is empty."""
    return min(len(a),len(b))/max(len(a),len(b)) if a and b else 0.0


def nw_identity(a: str, b: str, *, saturation_message: str = "alignment score saturation") -> float:
    """Symmetric global identity over alignment length; raise on score saturation."""
    if parasail is None:
        raise ModuleNotFoundError("parasail is required for nw_identity")
    values = []
    for left, right in ((a, b), (b, a)):
        result = parasail.nw_stats_striped_32(left, right, GAP_OPEN, GAP_EXTEND, parasail.blosum62)
        if result.saturated:
            raise ValueError(saturation_message)
        values.append(result.matches / result.length)
    return max(values)


def subdomain_containment_identity(
    a: str, b: str, *, min_short_len: int = 30, kmer: int = 6
) -> float:
    """Local identity normalized by the shorter sequence length (H4 fix).

    Catches truncated domain vs full-length multi-domain antigen pairs (e.g. RBD
    vs full Spike ectodomain) where ``length_coverage < 0.70`` forces global
    identity to zero. Uses a fast k-mer prefilter before Smith-Waterman.
    """
    sa, sb = str(a or ""), str(b or "")
    if not sa or not sb:
        return 0.0
    short, long_s = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    if len(short) < min_short_len:
        return 0.0
    if kmer > 0 and len(short) >= kmer:
        km_s = {short[i : i + kmer] for i in range(len(short) - kmer + 1)}
        km_l = {long_s[i : i + kmer] for i in range(len(long_s) - kmer + 1)}
        if not (km_s & km_l):
            return 0.0
    if parasail is not None:
        res1 = parasail.sw_stats_striped_32(short, long_s, GAP_OPEN, GAP_EXTEND, parasail.blosum62)
        res2 = parasail.sw_stats_striped_32(long_s, short, GAP_OPEN, GAP_EXTEND, parasail.blosum62)
        if res1.saturated or res2.saturated:
            raise ValueError("local alignment score saturation")
        return max(res1.matches, res2.matches) / float(len(short))
    sm = SequenceMatcher(None, short, long_s, autojunk=False)
    matched = sum(block.size for block in sm.get_matching_blocks())
    return matched / float(len(short))


# Subsets whose group-0 partner is an annotated nanobody chain
# (build_final_pyg_dataset.extract: snac_db anchors chain H, sabdab_vhh anchors
# the unique annotated VHH chain). Every other subset (train_rcsb, extra_*)
# assigns group 0 to the first chain of the strongest contact pair, so its
# VHH/antigen labels are not known to be correct.
ROLE_ANCHORED_SUBSETS = frozenset({"snac_db", "sabdab_vhh"})


def partner_roles_anchored(subset_source: object) -> bool:
    """True when a graph's VHH/antigen partner labels are annotation-anchored."""
    return str(subset_source or "") in ROLE_ANCHORED_SUBSETS


def partner_orientations(left_vhh, left_antigen, left_anchored: bool,
                         right_vhh, right_antigen, right_anchored: bool):
    """Relative partner orientations to test for cross-complex homology.

    Yields ``(left_as_vhh, right_as_vhh, left_as_antigen, right_as_antigen)``.
    The labelled orientation is always tested. For each complex whose roles
    are not anchored, the orientation with *that* complex's partners swapped
    is tested too, so a nanobody stored in the "antigen" slot is still
    compared with the other complex's nanobody under the VHH threshold (and
    its true antigen under the antigen threshold).

    Swapping BOTH complexes at once is NOT redundant with the labelled
    orientation when neither side is role-anchored: VHH and antigen use
    asymmetric homology thresholds (VHH >=0.80 identity with no coverage
    requirement; antigen >=0.30 identity AND >=0.70 length coverage), so a
    pair that fails the labelled orientation's antigen-vs-antigen comparison
    can still pass once both sides are swapped and compared under the (looser,
    no-coverage) VHH criterion instead. Omitting this orientation silently
    under-detects homology for non-role-anchored subsets (train_rcsb,
    extra_*), so it is tested explicitly below whenever both sides are
    unanchored.
    """
    yield left_vhh, right_vhh, left_antigen, right_antigen
    if not left_anchored:
        yield left_antigen, right_vhh, left_vhh, right_antigen
    if not right_anchored:
        yield left_vhh, right_antigen, left_antigen, right_vhh
    if not left_anchored and not right_anchored:
        yield left_antigen, right_antigen, left_vhh, right_vhh
