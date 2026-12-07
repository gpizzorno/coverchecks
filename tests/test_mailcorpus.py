"""Tests for maildir parsing (`coverchecks/mailcorpus.py`).

The tests use a synthetic maildir, since the Enron dataset is 423 MB and gitignored.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from coverchecks.mailcorpus import (
    message_timestamp,
    normalise_address,
    parse_maildir,
)

MESSAGE = """Message-ID: <{mid}.JavaMail.evans@thyme>
Date: {date}
From: {sender}
To: {to}
Subject: {subject}

{body}
"""


def write(root: Path, mailbox: str, folder: str, name: str, **fields: str) -> Path:
    """Drop one message into `<root>/<mailbox>/<folder>/<name>`."""
    defaults = {
        'mid': name,
        'date': 'Mon, 14 May 2001 09:30:00 -0700 (PDT)',
        'sender': 'alice@enron.com',
        'to': 'bob@enron.com',
        'subject': 'status',
        'body': 'hello',
    }
    path = root / mailbox / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MESSAGE.format(**{**defaults, **fields}))
    return path


# ---------------------------------------------------------------------------
# address handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(('raw', 'expected'), [
    ('Alice Smith <ALICE@Enron.com>', 'alice@enron.com'),
    ('bob@enron.com', 'bob@enron.com'),
    ("o'brien@enron.com", "o'brien@enron.com"),
    ('  carol@enron.com  ', 'carol@enron.com'),
])
def test_addresses_are_extracted_and_lowercased(raw: str, expected: str) -> None:
    assert normalise_address(raw) == expected


@pytest.mark.parametrize('date', ['Mon, 14 May 2001 16:30:00 -0000', 'Mon, 14 May 2001 16:30:00'])
def test_a_date_without_a_zone_is_read_as_utc(date: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The timestamp of a Date header without a zone does not depend on the machine's timezone."""
    import email  # noqa: PLC0415
    import time  # noqa: PLC0415

    message = email.message_from_string(f'Date: {date}\n\nbody\n')
    stamps = set()
    for zone in ('UTC', 'America/New_York'):
        monkeypatch.setenv('TZ', zone)
        time.tzset()
        stamps.add(message_timestamp(message))
    monkeypatch.undo()
    time.tzset()
    assert stamps == {989857800}


@pytest.mark.parametrize('raw', ['', 'not an address', 'Undisclosed recipients'])
def test_unusable_addresses_are_rejected(raw: str) -> None:
    assert normalise_address(raw) is None


def test_the_placeholder_address_is_rejected() -> None:
    """The dataset substitutes `no_address@` where a recipient could not be parsed.

    Kept, it would be a single hub joined to a large share of the network.
    """
    assert normalise_address('no_address@enron.com') is None


# ---------------------------------------------------------------------------
# deduplication
# ---------------------------------------------------------------------------


def test_the_same_message_in_two_mailboxes_counts_once(tmp_path: Path) -> None:
    """A message in the sender's `sent` folder and the recipient's `inbox` counts once."""
    write(tmp_path, 'alice', 'sent', 'm1')
    write(tmp_path, 'bob', 'inbox', 'm1')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert len(edges) == 1
    assert stats.duplicate == 1
    assert stats.messages_kept == 1


def test_distinct_messages_between_the_same_pair_both_count(tmp_path: Path) -> None:
    """Deduplication keys on message identity, not on the sender-recipient pair.

    The two messages differ only in when they were sent.
    """
    write(tmp_path, 'alice', 'sent', 'm1', mid='aaa',
          date='Mon, 14 May 2001 09:30:00 -0700')
    write(tmp_path, 'alice', 'sent', 'm2', mid='bbb',
          date='Mon, 14 May 2001 14:05:00 -0700')

    edges, _ = parse_maildir(tmp_path, 1998, 2002)

    assert len(edges) == 2


def test_a_message_without_an_id_is_skipped_and_counted(tmp_path: Path) -> None:
    path = tmp_path / 'alice' / 'sent' / 'm1'
    path.parent.mkdir(parents=True)
    path.write_text('Date: Mon, 14 May 2001 09:30:00 -0700\nFrom: a@x.com\nTo: b@x.com\n\nhi\n')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert edges == []
    assert stats.no_message_id == 1


# ---------------------------------------------------------------------------
# edges
# ---------------------------------------------------------------------------


def test_one_message_to_three_recipients_is_three_edges_sharing_an_id(tmp_path: Path) -> None:
    """The shared `message_id` lets a caller recover the message as a hyperedge later."""
    write(tmp_path, 'alice', 'sent', 'm1', to='b@enron.com, c@enron.com, d@enron.com')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert len(edges) == 3
    assert len({edge.message_id for edge in edges}) == 1
    assert stats.messages_kept == 1


def test_cc_and_bcc_recipients_are_included_without_double_counting(tmp_path: Path) -> None:
    path = write(tmp_path, 'alice', 'sent', 'm1', to='b@enron.com')
    path.write_text(
        path.read_text().replace(
            'Subject: status', 'Cc: c@enron.com\nBcc: b@enron.com\nSubject: status',
        ),
    )

    edges, _ = parse_maildir(tmp_path, 1998, 2002)

    assert sorted(edge.target for edge in edges) == ['b@enron.com', 'c@enron.com']


def test_a_message_to_oneself_produces_no_edge(tmp_path: Path) -> None:
    write(tmp_path, 'alice', 'sent', 'm1', to='alice@enron.com')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert edges == []
    assert stats.no_recipients == 1


def test_edges_come_back_in_temporal_order(tmp_path: Path) -> None:
    write(tmp_path, 'alice', 'sent', 'later', date='Tue, 15 May 2001 09:00:00 -0700')
    write(tmp_path, 'alice', 'sent', 'earlier', date='Mon, 14 May 2001 09:00:00 -0700')

    edges, _ = parse_maildir(tmp_path, 1998, 2002)

    assert [edge.timestamp for edge in edges] == sorted(edge.timestamp for edge in edges)


# ---------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------


def test_dates_outside_the_window_are_dropped_and_counted(tmp_path: Path) -> None:
    """The dataset carries `Date:` headers decades from the period it covers, and these are dropped and counted."""
    write(tmp_path, 'alice', 'sent', 'good')
    write(tmp_path, 'alice', 'sent', 'ancient', date='Mon, 31 Dec 1979 12:00:00 -0800')
    write(tmp_path, 'alice', 'sent', 'future', date='Wed, 01 Jan 2024 12:00:00 -0800')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert len(edges) == 1
    assert stats.out_of_range == 2
    assert set(stats.dropped_year) == {1979, 2024}


def test_an_unparseable_date_is_skipped_and_counted(tmp_path: Path) -> None:
    write(tmp_path, 'alice', 'sent', 'm1', date='sometime last week')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert edges == []
    assert stats.bad_date == 1


def test_an_inverted_year_range_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='min_year'):
        parse_maildir(tmp_path, 2002, 1998)


# ---------------------------------------------------------------------------
# traversal
# ---------------------------------------------------------------------------


def test_skipped_folders_are_not_parsed(tmp_path: Path) -> None:
    write(tmp_path, 'alice', 'sent', 'm1')
    write(tmp_path, 'alice', 'all_documents', 'm2')

    edges, _ = parse_maildir(tmp_path, 1998, 2002, frozenset({'all_documents'}))

    assert [edge.message_id for edge in edges] == ['<m1.JavaMail.evans@thyme>']


def test_an_empty_tree_yields_nothing(tmp_path: Path) -> None:
    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert edges == []
    assert stats.files == 0


def test_undecodable_bytes_do_not_abort_the_parse(tmp_path: Path) -> None:
    """The dataset mixes encodings, and one undecodable mailbox does not stop the run."""
    write(tmp_path, 'alice', 'sent', 'good')
    bad = tmp_path / 'bob' / 'inbox' / 'bad'
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b'Message-ID: <bad>\r\nFrom: \xff\xfe bad@enron.com\r\nTo: a@enron.com\r\n\r\n\xff')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert stats.parsed == 2
    assert len(edges) == 1


@pytest.mark.parametrize(('raw', 'expected'), [
    ("'blanchard@enron.com", 'blanchard@enron.com'),     # display name's closing quote
    ("12007'@enron.com", '12007@enron.com'),             # mangled numeric alias
    ('.leading@x.com', 'leading@x.com'),
    ('trailing.@x.com', 'trailing@x.com'),
    ("o'brien@enron.com", "o'brien@enron.com"),          # interior apostrophe is real
    ('e..haedicke@enron.com', 'e..haedicke@enron.com'),  # interior dots are how it appears
    ('a@x.com', 'a@x.com'),                              # single-character local part
])
def test_leaked_quotes_and_dots_are_repaired_not_dropped(raw: str, expected: str) -> None:
    """Mangled addresses are cleaned, not discarded.

    Quotes leak into addresses at both ends, `'blanchard@` from a display name's closing quote and `12007'@` from a
    numeric alias, and each leaked character makes a phantom node.
    Only the ends of the local part are stripped, and interior punctuation is left alone.
    """
    assert normalise_address(raw) == expected


def test_an_address_that_is_only_punctuation_is_rejected() -> None:
    assert normalise_address(chr(39) * 3 + '@enron.com') is None


def test_mass_mailings_can_be_capped(tmp_path: Path) -> None:
    """A message to 890 people projects to a near-clique amongst people who never corresponded.

    The cap is explicit, and the number dropped is reported.
    """
    write(tmp_path, 'alice', 'sent', 'small', to='b@enron.com, c@enron.com')
    write(tmp_path, 'alice', 'sent', 'blast',
          to=', '.join(f'p{i}@enron.com' for i in range(40)))

    uncapped, _ = parse_maildir(tmp_path, 1998, 2002)
    capped, stats = parse_maildir(tmp_path, 1998, 2002, max_recipients=10)

    assert len(uncapped) == 42
    assert len(capped) == 2
    assert stats.too_many_recipients == 1


def test_copies_with_different_message_ids_are_still_deduplicated(tmp_path: Path) -> None:
    """Copies are deduplicated even when their Message-IDs differ.

    The Enron corpus regenerates the Message-ID of every file, so keying on it would find no duplicates.
    """
    write(tmp_path, 'alice', 'sent', 'copy-a', mid='aaa')
    write(tmp_path, 'bob', 'inbox', 'copy-b', mid='bbb')  # same message, different ID

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert len(edges) == 1, 'the two copies should collapse into one delivery'
    assert stats.duplicate == 1
    # two identifiers for one message
    assert stats.distinct_message_ids == 2


def test_two_genuine_messages_to_the_same_people_at_once_are_kept(tmp_path: Path) -> None:
    """The subject is part of the key, so two messages to the same recipients in the same minute are both kept."""
    write(tmp_path, 'alice', 'sent', 'm1', mid='aaa', subject='budget')
    write(tmp_path, 'alice', 'sent', 'm2', mid='bbb', subject='schedule')

    edges, stats = parse_maildir(tmp_path, 1998, 2002)

    assert len(edges) == 2
    assert stats.duplicate == 0


def test_the_same_subject_to_different_people_is_not_a_duplicate(tmp_path: Path) -> None:
    write(tmp_path, 'alice', 'sent', 'm1', mid='aaa', to='b@enron.com')
    write(tmp_path, 'alice', 'sent', 'm2', mid='bbb', to='c@enron.com')

    edges, _ = parse_maildir(tmp_path, 1998, 2002)

    assert sorted(edge.target for edge in edges) == ['b@enron.com', 'c@enron.com']
