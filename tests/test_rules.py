"""One fixture per rule.

Rules are the product. They are data, so they need tests exactly as much as
code does - arguably more, since the person editing them may not write Python.

Every soft rule gets a fixture that must fire it, and most get one that must
not. The coverage test at the bottom fails if a rule exists that no test
exercises, which is what stops the rule set rotting as it grows.
"""

from __future__ import annotations

import dataclasses

import pytest

from silhouette.models import Outfit

from conftest import ROOT

# --------------------------------------------------------------- proportion


def test_high_break_elongates_fires_on_a_tucked_high_rise(fired_ids, W):
    o = Outfit(top=W["top_crop_rib_ivory"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    assert "high_break_elongates" in fired_ids(o, "weekend")


def test_high_break_elongates_does_not_fire_on_a_low_rise(fired_ids, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_jean_low_wash"], shoe=W["shoe_sneaker_white"])
    assert "high_break_elongates" not in fired_ids(o, "weekend")


def test_high_break_elongates_is_for_waistbands_not_dress_seams(fired_ids, W):
    """Dresses get their proportion credit from high_seam_elongates instead,
    so this rule's scores for top-and-bottom outfits stay as measured."""
    empire = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"])
    natural = Outfit(dress=W["dress_wrap_floral"], shoe=W["shoe_heel_blk_block"])
    assert "high_break_elongates" not in fired_ids(empire, "wedding_function")
    assert "high_break_elongates" not in fired_ids(natural, "dinner")


def test_high_seam_elongates_fires_on_empire_and_natural_seam_dresses(fired_ids, W):
    empire = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"])
    natural = Outfit(dress=W["dress_wrap_floral"], shoe=W["shoe_heel_blk_block"])
    column = Outfit(dress=W["dress_saree_teal"], shoe=W["shoe_heel_blk_block"])
    drop = Outfit(
        dress=dataclasses.replace(W["dress_wrap_floral"], waist_seam="drop"),
        shoe=W["shoe_heel_blk_block"],
    )
    assert "high_seam_elongates" in fired_ids(empire, "wedding_function")
    assert "high_seam_elongates" in fired_ids(natural, "dinner")
    # the saree has no seam at all: it is a column, not a high break
    assert "high_seam_elongates" not in fired_ids(column, "wedding_function")
    assert "high_seam_elongates" not in fired_ids(drop, "dinner")


def test_high_seam_elongates_credits_the_anarkali_beyond_a_waistband_ceiling(verdict_for, W):
    """The anarkali's lift (+0.19) is past the 0.12 that saturates the waistband
    rule; the seam rule's 0.20 ceiling is what lets that difference show."""
    _f, v = verdict_for(
        Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"]), "wedding_function"
    )
    fr = next(fr for fr in v.fired if fr.rule.id == "high_seam_elongates")
    assert 0.0 < fr.contribution < fr.rule.weight
    assert "seam sits at 31%" in fr.message


def test_high_seam_elongates_never_fires_on_top_and_bottom_outfits(wardrobe, cv, rules):
    from silhouette.solver import candidates, score

    for o in candidates(wardrobe, cv.frame):
        if o.dress is not None:
            continue
        for name in cv.contexts:
            s = score(o, cv, cv.context(name), rules)
            assert "high_seam_elongates" not in {fr.rule.id for fr in s.verdict.fired}, o.label()


def test_untucked_hem_cancels_the_rise(fired_ids, verdict_for, W):
    o = Outfit(top=W["top_blouse_struct_cream"], bottom=W["bot_wide_cream"], shoe=W["shoe_sneaker_white"])
    ids = fired_ids(o, "campus")
    assert "untucked_hem_cancels_the_rise" in ids
    assert "high_break_elongates" not in ids, "cannot both waste and exploit the rise"
    _f, v = verdict_for(o, "campus")
    assert any(fr.contribution < 0 for fr in v.fired if fr.rule.id == "untucked_hem_cancels_the_rise")


def test_tucking_flips_the_penalty_into_a_bonus(fired_ids, W):
    kw = dict(top=W["top_blouse_struct_cream"], bottom=W["bot_wide_cream"], shoe=W["shoe_sneaker_white"])
    assert "untucked_hem_cancels_the_rise" in fired_ids(Outfit(**kw), "campus")
    assert "high_break_elongates" in fired_ids(Outfit(tucked=True, **kw), "campus")


def test_heel_rule_needs_a_real_heel(fired_ids, W):
    kw = dict(top=W["top_crop_rib_ivory"], bottom=W["bot_wide_blk"])
    assert "heel_extends_the_leg_line" in fired_ids(Outfit(shoe=W["shoe_heel_blk_block"], **kw), "weekend")
    assert "heel_extends_the_leg_line" not in fired_ids(Outfit(shoe=W["shoe_sandal_tan_flat"], **kw), "weekend")


def test_long_outer_adds_vertical_line(fired_ids, W):
    kw = dict(top=W["top_tee_blk"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    assert "long_outer_adds_vertical_line" in fired_ids(Outfit(outer=W["out_duster_camel"], **kw), "weekend")
    assert "long_outer_adds_vertical_line" not in fired_ids(Outfit(outer=W["out_blazer_blk"], **kw), "weekend")


def test_drape_reads_as_one_column(fired_ids, W):
    assert "drape_reads_as_one_column" in fired_ids(
        Outfit(dress=W["dress_saree_teal"], shoe=W["shoe_heel_blk_block"]), "wedding_function"
    )
    # an empire seam IS a break, so the column rule must stay quiet
    assert "drape_reads_as_one_column" not in fired_ids(
        Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"]), "wedding_function"
    )


# ------------------------------------------------------------------ balance


def test_fitted_top_counterweights_volume(fired_ids, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    assert "fitted_top_counterweights_volume" in fired_ids(o, "weekend")


def test_counterweight_rule_needs_volume_below(fired_ids, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_skirt_pencil_blk"], shoe=W["shoe_sneaker_white"])
    assert "fitted_top_counterweights_volume" not in fired_ids(o, "office")


def test_volume_on_volume_loses_the_line(fired_ids, W):
    o = Outfit(top=W["top_hoodie_oversized_grey"], bottom=W["bot_palazzo_floral"], shoe=W["shoe_sneaker_white"])
    ids = fired_ids(o, "weekend")
    assert "volume_on_volume_loses_the_line" in ids
    assert "fitted_top_counterweights_volume" not in ids


def test_structure_above_balances_volume_below(fired_ids, W):
    """Puja's subtle rule: structure, not fabric, is the counterweight."""
    o = Outfit(top=W["top_blouse_puff_rust"], bottom=W["bot_wide_blk"], shoe=W["shoe_heel_blk_block"])
    ids = fired_ids(o, "office")
    assert "structure_above_balances_volume_below" in ids
    assert "flat_upper_under_high_volume" not in ids


def test_flat_upper_under_high_volume_is_the_mirror(fired_ids, verdict_for, W):
    o = Outfit(top=W["top_crop_rib_ivory"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    ids = fired_ids(o, "weekend")
    assert "flat_upper_under_high_volume" in ids
    assert "structure_above_balances_volume_below" not in ids
    # deliberately mild - advice, not a veto
    _f, v = verdict_for(o, "weekend")
    pen = next(fr for fr in v.fired if fr.rule.id == "flat_upper_under_high_volume")
    assert -0.60 < pen.contribution < 0.0
    assert v.total > 1.0, "the outfit must still read as good overall"


# ------------------------------------------------------------------- colour


def test_monochrome_column_rescues_central_break(fired_ids, W):
    o = Outfit(top=W["top_blouse_struct_cream"], bottom=W["bot_wide_cream"], shoe=W["shoe_sneaker_white"])
    ids = fired_ids(o, "campus")
    assert "monochrome_column_rescues_central_break" in ids
    assert "high_contrast_at_central_break" not in ids


def test_high_contrast_at_central_break(fired_ids, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_jean_bootcut_mid"], shoe=W["shoe_sneaker_white"])
    ids = fired_ids(o, "weekend")
    assert "high_contrast_at_central_break" in ids
    assert "monochrome_column_rescues_central_break" not in ids


def test_contrast_sharpens_a_high_break(fired_ids, W):
    """The interaction: the same contrast is good high and bad in the middle."""
    o = Outfit(top=W["top_crop_rib_ivory"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    ids = fired_ids(o, "weekend")
    assert "contrast_sharpens_a_high_break" in ids
    assert "high_contrast_at_central_break" not in ids


def test_pattern_competes_with_pattern(fired_ids, W):
    """Needs a synthetic fixture - see test_wardrobe_cannot_trigger_every_rule."""
    printed_top = dataclasses.replace(W["top_tee_blk"], id="synthetic_printed_tee", pattern="floral")
    o = Outfit(top=printed_top, bottom=W["bot_palazzo_floral"], shoe=W["shoe_sneaker_white"])
    assert "pattern_competes_with_pattern" in fired_ids(o, "weekend")


def test_one_pattern_is_not_overload(fired_ids, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_palazzo_floral"], shoe=W["shoe_sneaker_white"])
    assert "pattern_competes_with_pattern" not in fired_ids(o, "weekend")


def test_overdressed_is_soft_not_fatal(fired_ids, verdict_for, W):
    """The phase 0 correction, locked in as a test: a formality ceiling must
    never make an outfit infeasible."""
    o = Outfit(top=W["top_crop_rib_ivory"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    _f, v = verdict_for(o, "weekend")
    assert "overdressed_for_context" in {fr.rule.id for fr in v.fired}
    assert v.feasible, "overdressed must stay wearable"


# ----------------------------------------------------------- hard constraints


def test_formality_floor_rejects_underdressed(violated_ids, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_jean_bootcut_mid"], shoe=W["shoe_sandal_tan_flat"])
    assert "meets_context_formality_floor" in violated_ids(o, "dinner")


def test_formality_floor_passes_when_dressed_enough(violated_ids, W):
    o = Outfit(top=W["top_blouse_struct_cream"], bottom=W["bot_pleat_charcoal"], shoe=W["shoe_heel_blk_block"])
    assert "meets_context_formality_floor" not in violated_ids(o, "office")


def test_unavailable_garment_is_rejected(violated_ids, W):
    assert W["top_shirt_linen_white"].availability != "clean"
    o = Outfit(top=W["top_shirt_linen_white"], bottom=W["bot_wide_cream"], shoe=W["shoe_sneaker_white"])
    assert "everything_must_be_available" in violated_ids(o, "campus")


def test_salwar_only_with_a_kurta(violated_ids, verdict_for, W):
    tee = Outfit(top=W["top_tee_blk"], bottom=W["bot_salwar_white"], shoe=W["shoe_sandal_tan_flat"])
    assert "salwar_only_with_a_kurta" in violated_ids(tee, "campus")
    _f, v = verdict_for(tee, "campus")
    msg = dict((r.id, m) for r, m in v.violations)["salwar_only_with_a_kurta"]
    assert "White salwar" in msg and "Black fitted crew tee" in msg
    kurta = dataclasses.replace(tee, top=W["top_kurta_indigo"])
    assert "salwar_only_with_a_kurta" not in violated_ids(kurta, "campus")
    # only the salwar is bound to a kurta; other bottoms are not
    jeans = dataclasses.replace(tee, bottom=W["bot_jean_straight_indigo"])
    assert "salwar_only_with_a_kurta" not in violated_ids(jeans, "campus")


def test_nothing_over_a_hanbok(violated_ids, verdict_for, W):
    hanbok = dataclasses.replace(W["dress_anarkali_maroon"], id="dress_hanbok_test",
                                 name="Test hanbok", subcategory="hanbok")
    coat = Outfit(dress=hanbok, outer=W["out_duster_camel"], shoe=W["shoe_heel_blk_block"])
    assert "nothing_over_a_hanbok" in violated_ids(coat, "wedding_function")
    _f, v = verdict_for(coat, "wedding_function")
    msg = dict((r.id, m) for r, m in v.violations)["nothing_over_a_hanbok"]
    assert "Test hanbok" in msg and "Camel long duster" in msg
    bare = dataclasses.replace(coat, outer=None)
    assert "nothing_over_a_hanbok" not in violated_ids(bare, "wedding_function")
    # other dresses still take an outer layer
    anarkali = dataclasses.replace(coat, dress=W["dress_anarkali_maroon"])
    assert "nothing_over_a_hanbok" not in violated_ids(anarkali, "wedding_function")


@pytest.mark.parametrize("context", ["weekend", "campus", "office", "dinner", "wedding_function"])
def test_real_closet_suggestions_keep_the_set_rules(cv, rules, context):
    """The three rules came from the wearer's first labels on her real closet."""
    from silhouette.models import load_wardrobe
    from silhouette.solver import best

    real = load_wardrobe(ROOT / "data" / "wardrobe_real.csv")
    for p in best(real, cv, cv.context(context), rules, top_n=30, max_per_anchor=None):
        o = p.outfit
        if o.drape is not None and o.drape.subcategory == "dupatta":
            assert o.top is not None and o.top.subcategory == "kurta" or \
                o.bottom is not None and o.bottom.subcategory in ("lehenga", "sharara", "gharara") or \
                o.dress is not None and o.dress.subcategory in ("anarkali", "lehenga"), o.label()
        if o.bottom is not None and o.bottom.subcategory == "salwar":
            assert o.top is not None and o.top.subcategory == "kurta", o.label()
        if o.dress is not None and o.dress.subcategory == "hanbok":
            assert o.outer is None, o.label()


def test_warmth_band_rejects_too_much_insulation(violated_ids, W):
    o = Outfit(top=W["top_hoodie_oversized_grey"], bottom=W["bot_jean_straight_indigo"],
               outer=W["out_duster_camel"], shoe=W["shoe_sneaker_white"])
    assert "within_context_warmth_band" in violated_ids(o, "weekend")


def test_heel_limit_rejects_a_heel_taller_than_the_context_allows(violated_ids, cv, W):
    o = Outfit(top=W["top_blouse_struct_cream"], bottom=W["bot_pleat_charcoal"],
               shoe=W["shoe_heel_blk_block"])
    assert W["shoe_heel_blk_block"].heel_cm > cv.context("weekend").max_heel_cm
    assert "within_context_heel_limit" in violated_ids(o, "weekend")


def test_heel_limit_allows_a_heel_exactly_at_the_limit(violated_ids, cv, W):
    limit = cv.context("office").max_heel_cm
    at = dataclasses.replace(W["shoe_heel_blk_block"], heel_cm=limit)
    over = dataclasses.replace(W["shoe_heel_blk_block"], heel_cm=limit + 0.5)
    top, bottom = W["top_blouse_struct_cream"], W["bot_pleat_charcoal"]
    assert "within_context_heel_limit" not in violated_ids(Outfit(top=top, bottom=bottom, shoe=at), "office")
    assert "within_context_heel_limit" in violated_ids(Outfit(top=top, bottom=bottom, shoe=over), "office")


def test_heel_limit_rejection_names_the_shoe_and_the_limit(verdict_for, W):
    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_wide_blk"], shoe=W["shoe_heel_blk_block"])
    _f, v = verdict_for(o, "campus")
    msg = dict((r.id, m) for r, m in v.violations)["within_context_heel_limit"]
    assert "Black block heel" in msg and "7 cm" in msg and "5 cm" in msg


def test_heel_limit_does_nothing_when_the_context_sets_none(cv, rules, W):
    """A context imported from an older app export has no max_heel_cm."""
    from silhouette.geometry import compute
    from silhouette.rules import evaluate

    o = Outfit(top=W["top_tee_blk"], bottom=W["bot_wide_blk"], shoe=W["shoe_heel_blk_block"])
    unlimited = dataclasses.replace(cv.context("weekend"), max_heel_cm=None)
    v = evaluate(o, compute(o, cv.frame, cv.height_cm), cv, unlimited, rules)
    assert "within_context_heel_limit" not in {r.id for r, _ in v.violations}


def test_heel_limit_is_optional_in_style_cv(tmp_path):
    import yaml

    from silhouette.models import load_style_cv

    raw = yaml.safe_load((ROOT / "data" / "style_cv.yaml").read_text())
    for c in raw["contexts"]:
        c.pop("max_heel_cm", None)
    p = tmp_path / "cv.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert all(c.max_heel_cm is None for c in load_style_cv(p).contexts.values())


def test_style_cv_heel_limits(cv):
    assert {n: c.max_heel_cm for n, c in cv.contexts.items()} == {
        "weekend": 5, "campus": 5, "office": 8, "dinner": 9, "wedding_function": 9,
    }


@pytest.mark.parametrize("context", ["weekend", "campus", "office", "dinner", "wedding_function"])
def test_real_closet_serves_every_context_within_its_heel_limit(cv, rules, context):
    """The real closet was the reason for the limit: before it, the 8 cm pump
    topped campus. Every context still has outfits, and none breaks the limit."""
    from silhouette.models import load_wardrobe
    from silhouette.solver import best

    real = load_wardrobe(ROOT / "data" / "wardrobe_real.csv")
    ctx = cv.context(context)
    picks = best(real, cv, ctx, rules, top_n=3)
    assert len(picks) == 3
    assert all(p.outfit.shoe is None or p.outfit.shoe.heel_cm <= ctx.max_heel_cm for p in picks)


def test_goal_gating_silences_irrelevant_rules(cv, rules, W):
    """Someone who has not asked to look taller is not lectured about leg line."""
    from silhouette.geometry import compute
    from silhouette.rules import evaluate

    o = Outfit(top=W["top_crop_rib_ivory"], bottom=W["bot_wide_blk"], shoe=W["shoe_sneaker_white"])
    f = compute(o, cv.frame, cv.height_cm)
    no_goals = dataclasses.replace(cv, goals=[])
    v = evaluate(o, f, no_goals, cv.context("weekend"), rules)
    assert not any(fr.rule.goal for fr in v.fired)
    assert "elongate_lower_body" in v.skipped_goals


# ------------------------------------------------------------------ coverage


def test_every_rule_is_exercised_by_some_test(rules, request):
    """Fails when a rule is added without a fixture."""
    source = "".join(
        (request.path.parent / name).read_text()
        for name in ("test_rules.py", "test_drapes.py")
    )
    missing = [r.id for r in rules if r.id not in source]
    assert not missing, f"rules with no test fixture: {missing}"


def test_wardrobe_cannot_trigger_pattern_overload(wardrobe, cv):
    """A real coverage gap, recorded rather than hidden.

    `pattern_competes_with_pattern` needs two patterned garments in one
    assembly. The wardrobe holds two patterned pieces - a floral palazzo and a
    floral wrap dress - but they are a bottom and a dress, which are mutually
    exclusive slots. So no valid assembly can contain both, and the rule is
    unreachable from this wardrobe in practice.

    The rule is still correct and still unit-tested above with a synthetic
    fixture. This test asserts the gap directly, over every candidate the
    solver can actually build, rather than guessing from a garment count. It
    will fail the day a patterned top or outer layer is added, which is the
    moment the note above stops being true.
    """
    from silhouette.geometry import compute
    from silhouette.solver import candidates

    worst = max(
        compute(o, cv.frame, cv.height_cm).pattern_count
        for o in candidates(wardrobe, cv.frame)
    )
    assert worst < 2, (
        "an assembly with two patterns is now reachable, so the rule is no "
        "longer a coverage gap - delete this test and add a real fixture"
    )


# ----------------------------------------------------------- language policy


_FORBIDDEN_LANGUAGE = (
    r"\bflattering\b",
    r"\bflatter\b",
    r"\bslimming\b",
    r"\bhides?\b",
    r"\bdisguises?\b",
    r"\bcamouflages?\b",
    r"\bminimi[sz]es?\b",
    r"\bproblem area\b",
    r"\bfigure flaws?\b",
    r"\bbody flaws?\b",
    r"\bbalances? out your\b",
    r"\bcheats?\b",
    r"\bfakes?\b",
    r"\btricks? the eye\b",
    r"\bdresses? for your shape\b",
)


def test_rule_messages_follow_language_policy(rules):
    """Enforces docs/language-policy.md across every rule template."""
    import re

    hits: list[tuple[str, str]] = []
    for r in rules:
        text = " ".join(part for part in (r.explain, r.reject) if part)
        for pat in _FORBIDDEN_LANGUAGE:
            if re.search(pat, text, flags=re.IGNORECASE):
                hits.append((r.id, pat))
    assert not hits, f"language-policy violation in rule templates: {hits}"
