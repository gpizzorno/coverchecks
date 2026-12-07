#!/usr/bin/env python3
"""Build a directed, timestamped correspondence network from the CMU Enron corpus.

    python scripts/build_enron.py --corpus data/enron/maildir

Writes `data/enron/enron-edges.csv` (one row per delivered message) and
`data/enron/enron-nodes.csv` (address, name, job title, custodian flag).

Why this dataset
----------------
Enron is a public correspondence network: real directed correspondence, real timestamps, and the
specific network reported by Mall et al. (2014) to fragment under OSLOM into 1,970-3,149 communities at
every hierarchical level.

The SNAP `email-Enron` distribution is not this. It is undirected and carries no timestamps and no
text. This script parses the CMU corpus directly, the home of direction, time, and message
text.

Two pitfalls handled
--------------------
1. The same message appears in several mailboxes: once in the sender's `sent` folder and
   again in every recipient custodian's `inbox`. Counting them all inflates an edge's weight by
   the number of its participants who happen to be amongst the 148 custodians, which is an artefact of
   corpus construction rather than of the organization. Messages are therefore deduplicated by
   sender, recipients, time, and subject (`coverchecks.mailcorpus`; every file carries its own
   `Message-ID`), and the script reports the number of copies it collapsed.
2. Many `Date:` headers are wrong: the corpus contains timestamps from 1979 to 2024.
   Anything outside `--min-year`/`--max-year` is dropped and counted, rather than silently
   producing a temporal network with a 20-year tail.

Known limitation: address aliases are not merged
------------------------------------------------
Several custodians used more than one address (`mark.haedicke@enron.com` and
`mark.e.haedicke@enron.com` are the same person), so they appear as separate nodes and their
correspondence is split between them. `data/enron/employee-aliases.tsv` carries up to three
addresses for ~150 named people and would resolve most of it. It is not applied in this script because it
covers only the custodians, and merging a handful of identities inside a graph of tens of
thousands of unmerged addresses is a partial fix that makes the node set harder to describe
rather than easier. The split matters for any per-person claim, not for structural diagnostics.

Ground truth
------------
`--titles` attaches the EnronData.org custodian titles (derived from Shetty & Adibi's ex-employee
status report). These are ranks, not communities: 12 Directors, 12 Traders, 11 Vice Presidents,
and only a handful stating a business unit. Two VPs in different units have no reason to
correspond, so this is not a partition to score Omega against: it is node metadata, and Peel et
al. (2017) applies with full force. Enron serves structural diagnostics (community count,
fragmentation, hub behaviour, seed stability), not accuracy.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from coverchecks.mailcorpus import MailEdge, ParseStats, normalise_address, parse_maildir

DATA = Path('data/enron')

# `all_documents` and `discussion_threads` are the corpus's synthesized union and threaded views,
# so they are almost entirely copies of a custodian's real folders. They are not skipped:
# content deduplication removes the copies anyway, and skipping them would additionally discard
# the 4,421 messages (1.7% of the corpus) that exist nowhere else
SYNTHESISED_FOLDERS = frozenset({'all_documents', 'discussion_threads'})


def load_titles(path: Path) -> dict[str, dict[str, str]]:
    """Read the EnronData.org custodian TSV: folder, address, name, title (no header row)."""
    if not path.exists():
        return {}
    people: dict[str, dict[str, str]] = {}
    with path.open(newline='') as handle:
        for row in csv.reader(handle, delimiter='\t'):
            if len(row) < 3:  # noqa: PLR2004
                continue
            address = normalise_address(row[1])
            if address is None:
                continue
            people[address] = {
                'maildir': row[0].strip(),
                'name': row[2].strip(),
                'title': row[3].strip() if len(row) > 3 else '',  # noqa: PLR2004
            }
    return people


def main() -> int:
    """Parse the corpus and write the edge list and node table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=DATA / 'maildir')
    parser.add_argument('--titles', type=Path, default=DATA / 'custodians.tsv')
    parser.add_argument('--out-edges', type=Path, default=DATA / 'enron-edges.csv')
    parser.add_argument('--out-nodes', type=Path, default=DATA / 'enron-nodes.csv')
    parser.add_argument('--min-year', type=int, default=1998)
    parser.add_argument('--max-year', type=int, default=2002)
    parser.add_argument(
        '--skip-synthesised',
        action='store_true',
        help="skip the corpus's all_documents/discussion_threads views. ~50%% faster, but "
        'discards the 4,421 messages that exist only there.',
    )
    parser.add_argument(
        '--max-recipients',
        type=int,
        default=None,
        help="drop messages addressed to more than this many people. Enron's largest reaches "
        '890 recipients and 9,073 exceed 50. Each projects to a near-clique amongst people '
        'who may never have corresponded. Default: keep everything.',
    )
    args = parser.parse_args()

    if not args.corpus.exists():
        msg = (
            f'{args.corpus} not found. Fetch and unpack the corpus first:\n'
            '    curl -O https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz\n'
            '    tar -xzf enron_mail_20150507.tar.gz -C data/enron'
        )
        raise SystemExit(msg)

    print(f'Parsing {args.corpus} ...')
    skip = SYNTHESISED_FOLDERS if args.skip_synthesised else frozenset()
    edges, stats = parse_maildir(
        args.corpus,
        args.min_year,
        args.max_year,
        skip,
        args.max_recipients,
    )
    report(edges, stats, args)
    write_edges(edges, args.out_edges)
    write_nodes(edges, load_titles(args.titles), args.out_nodes, args.titles)
    print(f'\nWrote {args.out_edges} and {args.out_nodes}')
    return 0


def report(edges: list[MailEdge], stats: ParseStats, args: argparse.Namespace) -> None:
    """Print the counts kept and, more importantly, the counts discarded, by reason."""
    print(f'\n  files seen            {stats.files:>9,}')
    print(f'  parsed                {stats.parsed:>9,}')
    print(
        f'  duplicate copies      {stats.duplicate:>9,}  '
        '(same sender, recipients, time, and subject—see coverchecks/mailcorpus.py)',
    )
    print(f'  no Message-ID         {stats.no_message_id:>9,}')
    print(
        f'  distinct Message-IDs  {stats.distinct_message_ids:>9,}  '
        '(one per FILE in this corpus, so useless for deduplication)',
    )
    print(f'  unusable sender       {stats.no_sender:>9,}')
    print(f'  no recipients         {stats.no_recipients:>9,}')
    if args.max_recipients is not None:
        print(f'  too many recipients   {stats.too_many_recipients:>9,}  (over {args.max_recipients})')
    print(f'  unparseable date      {stats.bad_date:>9,}')
    print(f'  date out of range     {stats.out_of_range:>9,}  (outside {args.min_year}-{args.max_year})')
    if stats.dropped_year:
        worst = ', '.join(f'{year}: {n}' for year, n in stats.dropped_year.most_common(5))
        print(f'    most common bad years: {worst}')
    print(f'  messages kept         {stats.messages_kept:>9,}')
    print(f'  directed edges        {stats.edges:>9,}')
    print(f'  distinct addresses    {len({n for e in edges for n in (e.source, e.target)}):>9,}')


def write_edges(edges: list[MailEdge], path: Path) -> None:
    """Write one row per delivered message, ascending by time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('source', 'target', 'timestamp', 'message_id'))
        writer.writerows((e.source, e.target, e.timestamp, e.message_id) for e in edges)


def write_nodes(
    edges: list[MailEdge],
    people: dict[str, dict[str, str]],
    path: Path,
    titles_path: Path,
) -> None:
    """Write the node table, attaching custodian name and job title where known."""
    nodes = sorted({node for edge in edges for node in (edge.source, edge.target)})
    if not people:
        print(f'\n  ! no custodian titles at {titles_path}. Node table carries addresses only')
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('address', 'name', 'title', 'is_custodian'))
        for address in nodes:
            person = people.get(address, {})
            writer.writerow(
                (address, person.get('name', ''), person.get('title', ''), int(bool(person))),
            )

    titled = sum(1 for address in nodes if people.get(address, {}).get('title'))
    custodians = sum(1 for address in nodes if address in people)
    print(f'\n  custodians present    {custodians:>9,} of {len(people)}')
    print(f'  with a job title      {titled:>9,}')
    print('  titles are ranks (Director, Trader, VP), not communities—node metadata,')
    print('  not an accuracy benchmark. See the module docstring.')


if __name__ == '__main__':
    raise SystemExit(main())
