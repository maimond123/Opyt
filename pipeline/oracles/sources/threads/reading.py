"""The thread lane's cached session."""

from pipeline.ingestion.utils import SyncAuthError
from pipeline.platforms import sessions
from pipeline.platforms.x import conversation as x_conversation


def page(ctx, focal: str) -> list[dict]:
    if "session" not in ctx.cache:
        ctx.cache["session"] = sessions.x_session("https://x.com/home")
    session = ctx.cache["session"]
    try:
        return x_conversation.fetch_thread_page(focal, session)
    except SyncAuthError:
        ctx.cache.pop("session", None)
        raise
