"""
mcp_server/look_tools.py — `look`: search outside the library now, on X unless other sources are
named.

Thin: it reads the arguments and calls one flow, `pipeline/look/look.py`, which reads nothing
of the store and writes nothing. The description is the flow's, which the web's `look` shows too.
"""
from __future__ import annotations

from pipeline.look import look as look_flow
from pipeline.timeparse import utc_now


def register_look_tools(mcp) -> None:
    @mcp.tool(annotations={"title": "Look outside the library", "readOnlyHint": True,
                           "destructiveHint": False, "openWorldHint": True},
              description=look_flow.DESCRIPTION)
    def look(names: list | None = None, x_search: str | None = None,
             sources: list[str] | None = None, days: int | None = None) -> dict:
        return look_flow.run(names=names, sources=sources, days=days, x_search=x_search,
                             now=utc_now())
