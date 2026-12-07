"""Module for turning a maildir-style mail corpus into a directed, timestamped edge list."""

from __future__ import annotations

import email
import email.utils
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC
from email.message import Message
from pathlib import Path
from typing import cast

# a permissive address pattern, so that `normalise_address` repairs a mangled address
ADDRESS = re.compile(r"[\w.\-+']+@[\w.\-]+")

# characters stripped from the ends of an address's local part and domain
_LOCAL_EDGE_JUNK = "'."

RECIPIENT_HEADERS = ('To', 'Cc', 'Bcc')


@dataclass
class ParseStats:
    """Counts of the items read and discarded."""

    files: int = 0
    parsed: int = 0
    no_message_id: int = 0
    duplicate: int = 0
    distinct_message_ids: int = 0
    no_sender: int = 0
    no_recipients: int = 0
    too_many_recipients: int = 0
    bad_date: int = 0
    out_of_range: int = 0
    messages_kept: int = 0
    edges: int = 0
    dropped_year: Counter[int] = field(default_factory=Counter)


@dataclass(frozen=True)
class MailEdge:
    """A delivered message."""

    source: str
    target: str
    timestamp: int
    message_id: str


def normalise_address(raw: str) -> str | None:
    """Extract and lowercase the first address in a header value.

    Returns None for anything unusable, including the Enron corpus's `no_address@` placeholder.
    """
    found = ADDRESS.search(raw or '')
    if not found:
        return None
    clean = found.group(0).lower()
    if clean.count('@') != 1:
        return None

    local, domain = clean.split('@')
    local = local.strip(_LOCAL_EDGE_JUNK)
    domain = domain.strip(_LOCAL_EDGE_JUNK)
    if not local or not domain or local == 'no_address':
        return None
    return f'{local}@{domain}'


def message_recipients(message: Message) -> list[str]:
    """Return a message's deduplicated recipient addresses, in header order.

    To, Cc, and Bcc are all read, and an address in more than one of them counts once.
    """
    seen: dict[str, None] = {}
    for header in RECIPIENT_HEADERS:
        for candidate in ADDRESS.findall(message.get(header) or ''):
            if (clean := normalise_address(candidate)) is not None:
                seen.setdefault(clean, None)
    return list(seen)


def message_timestamp(message: Message) -> int | None:
    """Return a message's send time as a Unix timestamp, or None if unparseable.

    A Date header without a zone, or with ``-0000``, is read as UTC.
    """
    try:
        parsed = email.utils.parsedate_to_datetime(message.get('Date') or '')
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    try:
        return int(parsed.timestamp())
    except (OSError, OverflowError, ValueError):
        return None


def iter_message_files(root: Path, skip_folders: frozenset[str] = frozenset()) -> Iterator[Path]:
    """Yield every message file under a maildir tree.

    Arguments:
        root: The maildir root, containing one directory per mailbox.
        skip_folders: Folder names to skip, matched against the component directly below the mailbox.

    """
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        parts = path.relative_to(root).parts
        if skip_folders and len(parts) >= 2 and parts[1] in skip_folders:  # noqa: PLR2004
            continue
        yield path


def _screen_message(
    message: Message,
    stats: ParseStats,
    min_year: int,
    max_year: int,
    max_recipients: int | None,
) -> tuple[str, list[str], int] | None:
    """Return `(sender, targets, timestamp)` for a usable message, or None."""
    sender = normalise_address(message.get('From') or '')
    if sender is None:
        stats.no_sender += 1
        return None

    targets = [target for target in message_recipients(message) if target != sender]
    if not targets:
        stats.no_recipients += 1
        return None
    if max_recipients is not None and len(targets) > max_recipients:
        stats.too_many_recipients += 1
        return None

    timestamp = message_timestamp(message)
    if timestamp is None:
        stats.bad_date += 1
        return None

    # the header parsed above
    year = email.utils.parsedate_to_datetime(cast(str, message.get('Date'))).year
    if not min_year <= year <= max_year:
        stats.out_of_range += 1
        stats.dropped_year[year] += 1
        return None

    return sender, targets, timestamp


def parse_maildir(
    root: Path,
    min_year: int,
    max_year: int,
    skip_folders: frozenset[str] = frozenset(),
    max_recipients: int | None = None,
) -> tuple[list[MailEdge], ParseStats]:
    """Parse a maildir tree into deduplicated directed edges, one per delivered message.

    A message to three recipients becomes three edges sharing a `message_id`. Copies of one message
    are recognized by their sender, recipient set, send time, and subject, and a
    message sent outside `[min_year, max_year]` is dropped and counted by year.

    Arguments:
        root: The maildir root.
        min_year: Earliest send year to keep, inclusive.
        max_year: Latest send year to keep, inclusive.
        skip_folders: Passed to :func:`iter_message_files`.
        max_recipients: Drop messages addressed to more than this many people.

    Returns:
        `(edges, stats)`, the edges ascending by timestamp, with no edge from a sender to itself.

    Raises:
        ValueError: If `min_year` exceeds `max_year`.

    """
    if min_year > max_year:
        msg = f'min_year {min_year} is after max_year {max_year}'
        raise ValueError(msg)

    stats = ParseStats()
    seen_ids: set[str] = set()
    seen_content: set[tuple[str, tuple[str, ...], int, str]] = set()
    edges: list[MailEdge] = []

    for path in iter_message_files(root, skip_folders):
        stats.files += 1
        try:
            raw = path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        message = email.message_from_string(raw)
        stats.parsed += 1

        message_id = (message.get('Message-ID') or '').strip()
        if not message_id:
            stats.no_message_id += 1
            continue
        # counted over every file, to show that the corpus gives each copy of a message an identifier of its own
        seen_ids.add(message_id)

        screened = _screen_message(message, stats, min_year, max_year, max_recipients)
        if screened is None:
            continue
        sender, targets, timestamp = screened

        # key on the message's content
        content_key = (
            sender,
            tuple(sorted(targets)),
            timestamp,
            (message.get('Subject') or '').strip().lower(),
        )
        if content_key in seen_content:
            stats.duplicate += 1
            continue
        seen_content.add(content_key)

        stats.messages_kept += 1
        edges.extend(MailEdge(sender, target, timestamp, message_id) for target in targets)
        stats.edges += len(targets)

    stats.distinct_message_ids = len(seen_ids)
    edges.sort(key=lambda edge: (edge.timestamp, edge.source, edge.target))
    return edges, stats
