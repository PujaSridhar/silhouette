"""The drape slot: a dupatta or stole as an optional layer over an outfit.

Uses the sample wardrobe plus data/wardrobe_drapes.csv. The sample wardrobe
itself has no drape, so every number measured on it stays where it was; the
first tests here check exactly that.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from silhouette.evals.sampling import Task, outfit_from_label
from silhouette.evals.schema import Label
from silhouette.geometry import compute
from silhouette.models import Outfit, load_wardrobe, outfit_slot_key
from silhouette.solver import best, by_category, candidates, score

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def drapes():
    return load_wardrobe(ROOT / "data" / "wardrobe_drapes.csv")


@pytest.fixture(scope="session")
def D(drapes):
    return {g.id: g for g in drapes}


@pytest.fixture(scope="session")
def with_drapes(wardrobe, drapes):
    return wardrobe + drapes


# ------------------------------------------------------------ enumeration


def test_a_wardrobe_without_drapes_enumerates_exactly_as_before(wardrobe, cv):
    outs = list(candidates(wardrobe, cv.frame))
    assert all(o.drape is None for o in outs)
    assert len(outs) == 1548  # the number README and the W1 notes quote


def test_each_drape_adds_one_variant_of_every_outfit(wardrobe, with_drapes, drapes, cv):
    plain = list(candidates(wardrobe, cv.frame))
    draped = list(candidates(with_drapes, cv.frame))
    assert len(draped) == len(plain) * (1 + len(drapes))
    assert [o for o in draped if o.drape is None] == plain
    assert len({o.key for o in draped}) == len(draped)


def test_drape_is_its_own_slot_not_a_top_or_layer(with_drapes, cv):
    cat = by_category(with_drapes)
    assert {g.id for g in cat["drape"]} == {
        "drape_dupatta_mustard", "drape_dupatta_bandhani_red", "drape_stole_grey"}
    for o in candidates(with_drapes, cv.frame):
        if o.drape is not None:
            assert o.drape.category == "drape"
            assert o.drape not in (o.top, o.outer)


def test_her_real_dupatta_is_enumerated(cv):
    """Structural only: her ratings are still being filled in, so nothing here
    reads volume, structure or formality from her file."""
    real = load_wardrobe(ROOT / "data" / "wardrobe_real.csv", require_volume=False)
    dupatta = next(g for g in real if g.id == "drape_dupatta_teal")
    assert dupatta.category == "drape" and dupatta.subcategory == "dupatta"
    kurtas = [g for g in real if g.subcategory == "kurta"]
    assert kurtas
    small = ([g for g in real if g.category == "bottom"][:2]
             + [g for g in real if g.category == "shoe"][:2] + kurtas + [dupatta])
    assert any(o.drape is dupatta and o.top in kurtas for o in candidates(small, cv.frame))


# --------------------------------------------------------------- geometry


def test_a_drape_leaves_the_silhouette_alone(with_drapes, cv):
    """No break, lift, volume, structure or contrast change: a drape's effect
    is carried by its own rules, not by the geometry."""
    same = ("break_ratio", "apparent_leg", "lift", "hem_drop", "break_source", "is_column",
            "upper_volume", "lower_volume", "asymmetry", "upper_structure",
            "contrast_at_break", "heel_cm", "height_total")
    for o in candidates(with_drapes, cv.frame):
        if o.drape is None:
            continue
        a = compute(o, cv.frame, cv.height_cm)
        b = compute(dataclasses.replace(o, drape=None), cv.frame, cv.height_cm)
        for k in same:
            assert getattr(a, k) == getattr(b, k), k


def test_a_drape_counts_toward_formality_warmth_and_pattern(cv, W, D):
    base = Outfit(top=W["top_kurta_indigo"], bottom=W["bot_salwar_white"],
                  shoe=W["shoe_sandal_tan_flat"])
    bare = compute(base, cv.frame, cv.height_cm)
    red = compute(dataclasses.replace(base, drape=D["drape_dupatta_bandhani_red"]),
                  cv.frame, cv.height_cm)
    assert red.total_clo == pytest.approx(bare.total_clo + 0.08)
    assert red.max_formality == max(bare.max_formality, 0.62)
    assert red.pattern_count == bare.pattern_count + 1


# ------------------------------------------------------------------ rules


def test_dupatta_completes_the_set(fired_ids, verdict_for, W, D):
    dup = D["drape_dupatta_mustard"]
    kurta = Outfit(top=W["top_kurta_indigo"], bottom=W["bot_salwar_white"],
                   shoe=W["shoe_sandal_tan_flat"], drape=dup)
    assert "dupatta_completes_the_set" in fired_ids(kurta, "campus")
    anarkali = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"], drape=dup)
    assert "dupatta_completes_the_set" in fired_ids(anarkali, "wedding_function")
    # a kurta over jeans is still a kurta
    fusion = Outfit(top=W["top_kurta_indigo"], bottom=W["bot_jean_straight_indigo"],
                    shoe=W["shoe_sneaker_white"], drape=dup)
    assert "dupatta_completes_the_set" in fired_ids(fusion, "campus")


def test_the_set_counts_for_more_when_the_occasion_is_dressier(verdict_for, W, D):
    o = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"],
               drape=D["drape_dupatta_mustard"])

    def credit(ctx):
        _f, v = verdict_for(o, ctx)
        return next(fr.contribution for fr in v.fired if fr.rule.id == "dupatta_completes_the_set")

    assert credit("weekend") == pytest.approx(0.40 * 0.4)
    assert credit("weekend") == credit("campus")
    assert credit("weekend") < credit("dinner") < credit("office") < credit("wedding_function")
    assert credit("wedding_function") == pytest.approx(0.40)


def test_dupatta_only_with_its_set(violated_ids, verdict_for, W, D):
    dup = D["drape_dupatta_mustard"]
    tee = Outfit(top=W["top_tee_blk"], bottom=W["bot_jean_straight_indigo"],
                 shoe=W["shoe_sneaker_white"], drape=dup)
    assert "dupatta_only_with_its_set" in violated_ids(tee, "campus")
    _f, v = verdict_for(tee, "campus")
    assert "Mustard chanderi dupatta" in dict((r.id, m) for r, m in v.violations)["dupatta_only_with_its_set"]
    # a salwar is half a salwar kameez; without the kurta it is not the set
    cami = Outfit(top=W["top_cami_silk_blk"], bottom=W["bot_salwar_white"],
                  shoe=W["shoe_heel_blk_block"], drape=dup)
    assert "dupatta_only_with_its_set" in violated_ids(cami, "dinner")
    kurta = Outfit(top=W["top_kurta_indigo"], bottom=W["bot_jean_straight_indigo"],
                   shoe=W["shoe_sneaker_white"], drape=dup)
    anarkali = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"], drape=dup)
    assert "dupatta_only_with_its_set" not in violated_ids(kurta, "campus")
    assert "dupatta_only_with_its_set" not in violated_ids(anarkali, "wedding_function")
    # stoles go over anything
    stole = dataclasses.replace(tee, drape=D["drape_stole_grey"])
    assert "dupatta_only_with_its_set" not in violated_ids(stole, "campus")


def test_every_dupatta_outfit_earns_the_set_credit_or_is_rejected(with_drapes, cv, rules):
    """dupatta_completes_the_set and dupatta_only_with_its_set share one
    condition, negated. Exactly one applies to every outfit carrying a
    dupatta, and neither to a stole or to no drape at all."""
    ctx = cv.context("dinner")
    for o in candidates(with_drapes, cv.frame):
        v = score(o, cv, ctx, rules).verdict
        credit = any(fr.rule.id == "dupatta_completes_the_set" for fr in v.fired)
        rejected = any(r.id == "dupatta_only_with_its_set" for r, _ in v.violations)
        if o.drape is not None and o.drape.subcategory == "dupatta":
            assert credit != rejected, o.label()
        else:
            assert not credit and not rejected, o.label()


def test_a_stole_is_neutral(with_drapes, wardrobe, cv, rules, D):
    """Nothing rewards or penalises a plain stole for itself, so it never
    pushes an outfit ahead of the same outfit without it."""
    for name in cv.contexts:
        ctx = cv.context(name)
        for o in list(candidates(wardrobe, cv.frame))[::25]:
            bare = score(o, cv, ctx, rules)
            stole = score(dataclasses.replace(o, drape=D["drape_stole_grey"]), cv, ctx, rules)
            assert stole.total <= bare.total + 1e-12


def test_one_drape_at_a_time(violated_ids, W, D):
    saree = Outfit(dress=W["dress_saree_teal"], shoe=W["shoe_heel_blk_block"],
                   drape=D["drape_dupatta_mustard"])
    assert "one_drape_at_a_time" in violated_ids(saree, "wedding_function")
    stole = dataclasses.replace(saree, drape=D["drape_stole_grey"])
    assert "one_drape_at_a_time" in violated_ids(stole, "wedding_function")
    anarkali = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"],
                      drape=D["drape_dupatta_mustard"])
    assert "one_drape_at_a_time" not in violated_ids(anarkali, "wedding_function")
    assert "one_drape_at_a_time" not in violated_ids(
        dataclasses.replace(saree, drape=None), "wedding_function")


def test_no_drape_over_a_hanbok(verdict_for, W, D):
    """A hanbok is complete as it is. Its fit is not 'draped', so it is
    caught by subcategory, the way a saree is."""
    hanbok = dataclasses.replace(W["dress_anarkali_maroon"], id="dress_hanbok_test",
                                 name="Test hanbok", subcategory="hanbok")
    for drape in ("drape_dupatta_mustard", "drape_stole_grey"):
        o = Outfit(dress=hanbok, shoe=W["shoe_heel_blk_block"], drape=D[drape])
        _f, v = verdict_for(o, "wedding_function")
        msgs = {r.id: m for r, m in v.violations}
        assert "one_drape_at_a_time" in msgs
        assert "Test hanbok" in msgs["one_drape_at_a_time"]
    bare = Outfit(dress=hanbok, shoe=W["shoe_heel_blk_block"])
    _f, v = verdict_for(bare, "wedding_function")
    assert "one_drape_at_a_time" not in {r.id for r, _ in v.violations}


def test_real_closet_hanbok_is_never_suggested_with_a_drape(cv, rules):
    real = load_wardrobe(ROOT / "data" / "wardrobe_real.csv")
    ids = {g.id for g in real}
    assert "dress_hanbok_red_navy" in ids
    assert not ids & {"bot_lehenga_maroon", "out_jacket_crop_navy"}
    assert any(g.category == "drape" for g in real)
    for ctx in cv.contexts.values():
        for p in best(real, cv, ctx, rules, top_n=50, max_per_anchor=None):
            if p.outfit.dress is not None and p.outfit.dress.subcategory == "hanbok":
                assert p.outfit.drape is None


def test_drape_rule_messages_name_the_drape(verdict_for, W, D):
    o = Outfit(dress=W["dress_anarkali_maroon"], shoe=W["shoe_heel_blk_block"],
               drape=D["drape_dupatta_mustard"])
    _f, v = verdict_for(o, "wedding_function")
    msg = next(fr.message for fr in v.fired if fr.rule.id == "dupatta_completes_the_set")
    assert "Mustard chanderi dupatta" in msg


# ----------------------------------------------------------------- solver


def test_suggestions_without_drapes_are_unchanged_by_the_slot(wardrobe, with_drapes, cv, rules):
    """Adding drapes may add a dupatta where it earns its place, but every
    other suggestion is the very same outfit with the very same score."""
    for name in cv.contexts:
        ctx = cv.context(name)
        before = best(wardrobe, cv, ctx, rules, top_n=3)
        after = best(with_drapes, cv, ctx, rules, top_n=3)
        for s in after:
            if s.outfit.drape is None:
                match = [b for b in before if b.outfit.key == s.outfit.key]
                assert match and match[0].total == s.total


def test_dupatta_tops_the_wedding_function_with_the_anarkali(with_drapes, cv, rules):
    top = best(with_drapes, cv, cv.context("wedding_function"), rules, top_n=1)[0]
    assert top.outfit.dress is not None and top.outfit.dress.subcategory == "anarkali"
    assert top.outfit.drape is not None and top.outfit.drape.subcategory == "dupatta"


def test_no_dupatta_is_suggested_without_its_set(with_drapes, cv, rules):
    for name in cv.contexts:
        for s in best(with_drapes, cv, cv.context(name), rules, top_n=10, max_per_anchor=None):
            if s.outfit.drape is not None and s.outfit.drape.subcategory == "dupatta":
                assert any(fr.rule.id == "dupatta_completes_the_set" for fr in s.verdict.fired)


# ----------------------------------------------------------- labels / keys


def test_keys_without_a_drape_keep_their_old_shape():
    ids = {"top": "a", "bottom": "b", "shoe": "c"}
    assert outfit_slot_key(ids.get) == "a|b|-|-|c"
    ids["drape"] = "d"
    assert outfit_slot_key(ids.get) == "a|b|-|-|c|drape=d"


def test_a_saved_rating_carries_the_drape(with_drapes, cv, rules, W, D):
    o = Outfit(top=W["top_kurta_indigo"], bottom=W["bot_salwar_white"],
               shoe=W["shoe_sandal_tan_flat"], drape=D["drape_dupatta_mustard"])
    t = Task(o, "campus", score(o, cv, cv.context("campus"), rules))
    lab = Label(
        id="l1", context="campus", overall=4, would_wear=True, labeller="t",
        outfit={"top": "top_kurta_indigo", "bottom": "bot_salwar_white", "dress": None,
                "outer": None, "shoe": "shoe_sandal_tan_flat",
                "drape": "drape_dupatta_mustard", "tucked": False},
    )
    assert lab.outfit_key == t.key
    back = outfit_from_label(lab, {g.id: g for g in with_drapes})
    assert back.key == o.key and back.drape is D["drape_dupatta_mustard"]
    bare = Task(dataclasses.replace(o, drape=None), "campus", t.scored)
    assert bare.key != t.key
