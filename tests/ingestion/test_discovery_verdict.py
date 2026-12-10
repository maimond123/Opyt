"""`verdict.judge` — the decision table, one
case per row, drawn from a dry run where it can be. Plain values: no network, no
store."""

import pytest

from pipeline.oracles.discovery.backlink import Facts
from pipeline.oracles.discovery.verdict import Candidate, judge

ROOT = "x.com/aleximas"
IDS = frozenset({ROOT, "aleximas.com"})          # the root and what its bio declares
KNOWN = frozenset({ROOT})


def _one(c, facts=None, *, known=KNOWN, ids=IDS):
    (v,) = judge([c], {c.key: facts} if facts else {}, oracle_ids=ids, known=known)
    return v


def test_linked_from_their_posts_and_linking_back_is_sure():
    """Alex Imas's Substack: in his posts, and its author profile names his X."""
    c = Candidate("aleximas.substack.com", "https://aleximas.substack.com", post_count=41)
    v = _one(c, Facts(c.key, True, frozenset({ROOT}), None, True))
    assert v.verdict == "sure" and v.source_type == "substack"
    assert v.reasons == ("in 41 of their posts", "links back to their X")


def test_a_site_that_links_someone_else_drops():
    """macromostly links @econberger, not Imas: it is someone he cites."""
    c = Candidate("macromostly.substack.com", "https://macromostly.substack.com", post_count=3)
    assert _one(c, Facts(c.key, True, frozenset({"x.com/econberger"}), None, True)).verdict == "drop"


def test_a_redirect_to_a_known_source_merges_silently():
    """herbiebradley.substack.com now serves pathwaysai.org, his root."""
    c = Candidate("herbiebradley.substack.com", "https://herbiebradley.substack.com", post_count=3)
    v = _one(c, Facts(c.key, True, frozenset({"x.com/herbiebradley"}), "pathwaysai.org", True),
             known=frozenset({"x.com/herbiebradley", "pathwaysai.org"}),
             ids=frozenset({"x.com/herbiebradley", "pathwaysai.org"}))
    assert v.verdict == "merge" and v.reasons == ()


@pytest.mark.parametrize("c", [
    Candidate("github.com/someone", "https://github.com/someone", post_count=2),
    Candidate("github.com/bowang-lab", "https://github.com/orgs/bowang-lab",
              declared="in their X bio")])
def test_a_github_account_gets_no_row(c):
    """Ruled 2026-12-05: OPYT keeps the repos their posts link, never their GitHub account, linked
    from their posts and linking back or declared in their bio."""
    assert _one(c, Facts(c.key, True, frozenset({ROOT}), None, True)).verdict == "drop"


@pytest.mark.parametrize("writes,verdict", [(True, "site"), (False, "also"), (None, "drop")])
def test_a_website_of_theirs_is_a_link_its_sample_names(writes, verdict):
    """executor.sh: Rhys's product, linked in 24 posts, linking back. A website is never pulled
    (2026-12-05): its sample says whether it is where they write (`site`) or a project (`also`),
    and one not yet sampled waits for a later pass."""
    c = Candidate("executor.sh", "https://executor.sh", post_count=24)
    v = _one(c, Facts(c.key, True, frozenset({"x.com/rhyssullivan"}), None, None, writes=writes),
             ids=frozenset({"x.com/rhyssullivan"}), known=frozenset({"x.com/rhyssullivan"}))
    assert v.verdict == verdict and v.source_type == "blog"


def test_a_custom_domain_substack_is_a_substack():
    """writing.nikunjk.com is served by Substack: pulled like any Substack, never sampled."""
    c = Candidate("writing.nikunjk.com", "https://writing.nikunjk.com", declared="in their X bio")
    v = _one(c, Facts(c.key, True, frozenset({ROOT}), None, True, substack=True))
    assert v.verdict == "sure" and v.source_type == "substack"


def test_a_handle_inside_a_post_never_counts():
    c = Candidate("x.com/someoneelse", "https://x.com/someoneelse", post_count=9)
    assert _one(c).verdict == "drop"


def test_an_x_a_profile_of_theirs_declares_is_sure():
    c = Candidate("x.com/gergelyorosz", "https://x.com/GergelyOrosz",
                  declared="on their Substack profile")
    v = _one(c)
    assert v.verdict == "sure" and v.source_type == "x"
    assert v.reasons == ("on their Substack profile",)


def test_a_research_profile_a_profile_of_theirs_declares_is_also():
    c = Candidate("scholar.google.com/citations?user=P8EMNvkAAAAJ",
                  "https://scholar.google.com/citations?user=P8EMNvkAAAAJ",
                  declared="on their site")
    v = _one(c)
    assert v.verdict == "also" and v.reasons == ("scholar.google.com",)


def test_a_research_profile_only_in_posts_drops():
    c = Candidate("arxiv.org/a/roberts_d_3.html", "https://arxiv.org/a/roberts_d_3.html",
                  post_count=2)
    assert _one(c).verdict == "drop"


def test_a_declared_orcid_is_sure():
    c = Candidate("orcid.org/0000-0002-4027-364X", "https://orcid.org/0000-0002-4027-364X",
                  declared="on their site")
    v = _one(c)
    assert v.verdict == "sure" and v.reasons == ("their ORCID", "on their site")


def test_a_declared_site_that_could_not_be_read_waits_for_a_later_pass():
    """aleximas.com is in his bio; nothing answered its read, so it is not judged this pass."""
    c = Candidate("aleximas.com", "https://aleximas.com", post_count=4,
                  declared="in their X bio")
    assert _one(c).verdict == "drop"


@pytest.mark.parametrize("posts", [1, 6])
def test_a_site_that_could_not_be_read_is_dropped_however_often_it_is_linked(posts):
    """Ruled 2026-10-14: OPYT could not pull it, so it is never offered. wsj.com was asked about
    in all five onboarding runs; cell.com six times from one person."""
    c = Candidate("cell.com", "https://www.cell.com/cell/fulltext/x", post_count=posts)
    assert _one(c, Facts(c.key)).verdict == "drop"


def test_one_hop_needs_its_own_link_back():
    """herbiebradley.com is listed on the Pathways author profile. Listed and linking back is
    sure; listed alone is not."""
    c = Candidate("herbiebradley.com", "https://herbiebradley.com", via="pathwaysai.org")
    site = _one(c, Facts(c.key, True, frozenset({ROOT}), None, None, writes=True))
    assert site.verdict == "site" and site.reasons == ("listed on pathwaysai.org",
                                                       "links back to their X")
    assert _one(c, Facts(c.key, True, frozenset(), None, None, writes=True)).verdict == "drop"


def test_known_sources_get_no_verdict_and_the_order_is_the_most_linked_first():
    cands = [Candidate("b.example", "https://b.example", post_count=1),
             Candidate("a.example", "https://a.example", post_count=5),
             Candidate(ROOT, "https://x.com/aleximas", declared="on their Substack profile"),
             Candidate("c.example", "https://c.example", post_count=9)]
    facts = {"a.example": Facts("a.example", True, frozenset({ROOT}), None, True, writes=True),
             "b.example": Facts("b.example", True, frozenset({ROOT}), None, True, writes=True)}
    got = judge(cands, facts, oracle_ids=IDS, known=KNOWN)
    assert [(v.key, v.verdict) for v in got] == [
        ("a.example", "site"), ("b.example", "site"), ("c.example", "drop")]


def test_a_site_declared_on_another_profile_of_theirs_carries_that_profiles_reason():
    """What their GitHub profile declares is theirs as what the root declares
    is, and says where it was declared."""
    c = Candidate("soren-tools.example", "https://soren-tools.example",
                  declared="on their GitHub profile")
    v = _one(c, Facts(c.key, True, frozenset(), None, True, writes=True))
    assert v.verdict == "site" and v.reasons == ("on their GitHub profile",)
