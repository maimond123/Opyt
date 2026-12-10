"""The look unit's import-direction contract (S3, S5, S7) — the "Allowed imports" table,
checked against the code.

What a reader of the unit relies on, and what an edit can break without failing any behaviour
test:
  • every module imports only what its row allows, so every arrow points down and the unit has no
    cycle;
  • the paper and GitHub transport the unit handed to platforms imports nothing of look, so
    platforms stays below it;
  • outside the unit, only the files named in IMPORTERS import `pipeline.look`: the
    foundations below (the store, the writes, the worker) never reach up into it;
  • the modules retired from the unit stay deleted;
  • imports sit at the top of the file, and `pipeline/look/__init__.py` stays empty.

Relative imports are resolved, as in tests/test_server_import_contract.py.
Changing the table is changing the design, not a way to make a red test green.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INTERNAL = ("opyt_core", "pipeline", "service", "mcp_server", "config")

F = "pipeline.look."
_LOG, _TIME = "pipeline.ingestion.utils", "pipeline.timeparse"
_REGISTRY = "pipeline.platforms.papers.registry"
ALLOWED: dict[str, set[str]] = {
    # ── the leaves: decisions and shapes that import nothing of the unit ──
    "pipeline/look/intake.py": set(),
    "pipeline/look/candidates.py": set(),
    # ── the source contract, its five implementations, and the registry ──
    "pipeline/look/source_search.py": {F + "candidates"},
    "pipeline/look/arxiv_candidates.py": {F + "candidates", "pipeline.platforms.papers.arxiv"},
    "pipeline/look/github_candidates.py": {"pipeline.platforms.github.search",
                                           F + "candidates"},
    # OpenAlex asks for a landscape's works in a different order from a short window's, which is
    # the unit's one window decision (`lanes.landscape`).
    "pipeline/look/openalex_candidates.py": {F + "lanes", F + "candidates",
                                             "pipeline.platforms.papers.openalex", _REGISTRY},
    # X searches on the user's session (`sessions`) and reads X's dates with the renderer's
    # parse; Substack finds a post's mention of the name with the name check's own reading
    # (`intake.mention`).
    "pipeline/look/x_candidates.py": {F + "candidates", "pipeline.ingestion.x_render",
                                      "pipeline.platforms.sessions",
                                      "pipeline.platforms.x.search"},
    "pipeline/look/substack_candidates.py": {F + "candidates", F + "intake", _TIME,
                                             "pipeline.platforms.substack.search"},
    "pipeline/look/adapters.py": {F + "arxiv_candidates", F + "github_candidates",
                                  F + "openalex_candidates", F + "x_candidates",
                                  F + "substack_candidates", F + "source_search"},
    # ── searching now: the side-by-side search `look` runs, and `look`'s flow. A find's card
    #    carries the `cite` link every search hit carries. ──
    # A source's failure becomes its status through `refusals`, the one place a refusal's
    # meaning is decided (docs/plans/2026-12-07-refusals-keep-their-reason.md).
    "pipeline/look/lanes.py": {F + "candidates", F + "intake", F + "source_search", _LOG,
                               "pipeline.retrieval.cards", "pipeline.refusals"},
    # `look` shows a landscape in the order the sources ranked it and news newest first, the same
    # line `lanes.landscape` draws for OpenAlex's own order, so the two cannot disagree. It reports
    # the lines X was sent as the X adapter builds them.
    "pipeline/look/look.py": {F + "adapters", F + "lanes", F + "x_candidates"},
}
INIT = "pipeline/look/__init__.py"
# The transport the unit hands to platforms. It returns records; look maps them.
PLATFORMS = ("pipeline/platforms/papers/registry.py", "pipeline/platforms/papers/arxiv.py",
             "pipeline/platforms/papers/openalex.py", "pipeline/platforms/github/search.py",
             "pipeline/platforms/github/api.py", "pipeline/platforms/errors.py",
             "pipeline/platforms/papers/lookup.py", "pipeline/platforms/papers/pdf.py",
             "pipeline/platforms/x/search.py", "pipeline/platforms/substack/search.py")
# Outside the package, the only files that may import `pipeline.look`: `look`'s tool, which
# calls its flow, and the web's connector, which shows `look`'s description and relays the call
# to the Mac.
IMPORTERS = {"mcp_server/look_tools.py", "service/connector.py"}
# Retired modules; their code lives in pipeline/look/ and platforms'
# pipeline/platforms/papers/{registry,arxiv,openalex}.py. The background searches and admissions,
# their stores and decisions went with `watch` and `latest` on 2026-12-06
# (docs/plans/2026-12-06-delete-latest-and-watch.md), and what was left of `pipeline/frontier/`
# became this package the same day (docs/plans/2026-12-06-after-watch-cleanup.md).
RETIRED = [*(f"pipeline/kb/frontier_{m}.py"
             for m in ("surface", "queries", "watchlist", "sources", "execute", "admit")),
           "pipeline/frontier",
           "mcp_server/frontier_tools.py"]


def _module_of(rel: str) -> str:
    return rel[:-3].replace("/", ".").removesuffix(".__init__")


def _imported(rel: str, tree: ast.AST) -> list[tuple[int, str]]:
    """Every repository module `rel` imports, as `(line, dotted name)`, relative ones resolved."""
    package = _module_of(rel).rsplit(".", 1)[0]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                anchor = ".".join(parts[:len(parts) - node.level + 1])
                base = f"{anchor}.{base}" if base else anchor
            for a in node.names:
                full = f"{base}.{a.name}"
                is_module = (ROOT / (full.replace(".", "/") + ".py")).exists()
                out.append((node.lineno, full if is_module else base))
    return [(ln, m) for ln, m in out if m.split(".")[0] in INTERNAL]


def _parse(rel: str) -> ast.AST:
    return ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)


def _repository_files(*tops: str) -> list[str]:
    return sorted(str(p.relative_to(ROOT)) for top in tops for p in (ROOT / top).rglob("*.py"))


def _is_look(mod: str) -> bool:
    return mod == F.rstrip(".") or mod.startswith(F)


def violations_of_the_table() -> list[str]:
    bad = []
    for rel, allowed in ALLOWED.items():
        for line, mod in _imported(rel, _parse(rel)):
            if mod not in allowed:
                bad.append(f"{rel}:{line} imports {mod}, which its row does not allow")
    return bad


def platforms_reaching_up() -> list[str]:
    bad = []
    for rel in PLATFORMS:
        for line, mod in _imported(rel, _parse(rel)):
            if _is_look(mod):
                bad.append(f"{rel}:{line} imports {mod}: platforms' transport returns records "
                           f"and imports nothing of look")
    return bad


def reaches_into_the_unit() -> list[str]:
    bad = []
    for rel in _repository_files(*INTERNAL):
        if rel.startswith("pipeline/look/"):
            continue
        for line, mod in _imported(rel, _parse(rel)):
            if _is_look(mod) and rel not in IMPORTERS:
                bad.append(f"{rel}:{line} imports {mod}: only the files in IMPORTERS import "
                           f"pipeline.look")
    return bad


def imports_inside_functions() -> list[str]:
    bad = []
    for rel in ALLOWED:
        for fn in ast.walk(_parse(rel)):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    bad.append(f"{rel}:{node.lineno} imports inside {fn.name}()")
    return bad


def test_every_module_imports_only_what_its_row_allows():
    assert violations_of_the_table() == []


def test_every_module_of_the_unit_has_a_row():
    unit = set(_repository_files("pipeline/look")) - {INIT}
    assert sorted(unit - set(ALLOWED)) == []


def test_platforms_transport_imports_nothing_of_look():
    assert platforms_reaching_up() == []


def test_nothing_outside_the_unit_reaches_into_it_but_its_named_importers():
    assert reaches_into_the_unit() == []


def test_the_modules_the_restructure_deleted_stay_deleted():
    assert [rel for rel in RETIRED if (ROOT / rel).exists()] == []


def test_imports_sit_at_the_top():
    assert imports_inside_functions() == []


def test_the_package_init_stays_empty():
    assert (ROOT / INIT).read_text(encoding="utf-8").strip() == "", f"{INIT} must stay empty"
