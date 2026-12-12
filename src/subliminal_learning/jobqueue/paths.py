"""Home-directory aliases: run a cell written on one node on a node that mounts the same
home under another path.

One NFS home can be mounted at different paths on different nodes (``/home/<user>``
on most, ``/home2/<user>`` on one). A driver writes absolute paths of its own node into
job commands, queue ``cwd`` and env values; a pool on the other node rewrites every
alias prefix to its own home before it starts the cell. The aliases come from the GPU
policy (``home_aliases``), never from guesses.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping


def _pattern(alias: str) -> re.Pattern[str]:
    # An alias only counts as a whole path start: not inside a longer path component
    # (``/data/home/u``) and followed by ``/``, the end, or a separator.
    return re.compile(r"(?<![\w/.-])" + re.escape(alias) + r"(?=/|$|[\s\"':,;=])")


def localize(text: str, aliases: Iterable[str], home: str) -> str:
    """Rewrite every path that starts with a home alias to start with ``home``.

    Args:
        text: A command line, path or env value.
        aliases: Absolute home paths that name the same directory as ``home``.
        home: This node's home directory.

    Returns:
        ``text`` with each alias prefix rewritten; unchanged when no alias differs
        from ``home``.
    """
    home = home.rstrip("/")
    for alias in sorted({a.rstrip("/") for a in aliases}, key=len, reverse=True):
        if alias and alias != home:
            text = _pattern(alias).sub(lambda _m: home, text)
    return text


def localize_env(
    env: Mapping[str, str], aliases: Iterable[str], home: str
) -> dict[str, str]:
    """``env`` with :func:`localize` applied to every value."""
    aliases = tuple(aliases)
    return {k: localize(v, aliases, home) for k, v in env.items()}
