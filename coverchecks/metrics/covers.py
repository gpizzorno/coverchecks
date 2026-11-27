"""Utilities for working with covers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# a cover, community_id -> members
Cover = Mapping[Any, Sequence[Any]]


def node_universe(*covers: Cover) -> list[Any]:
    """Return the sorted union of every node appearing in the given covers."""
    nodes = {node for cover in covers for members in cover.values() for node in members}
    return sorted(nodes, key=repr)


def _given_universe(nodes: list[Any] | None, *covers: Cover) -> list[Any]:
    """Return the node universe a cover comparison runs over, `nodes` if given and else the covers' own union.

    Raises:
        ValueError: if a cover holds a node outside `nodes`.

    """
    if nodes is None:
        return node_universe(*covers)
    node_list = list(nodes)
    universe = set(node_list)
    for cover in covers:
        stray = {node for members in cover.values() for node in members} - universe
        if stray:
            example = next(iter(stray))
            msg = (
                f'{len(stray)} node(s) of a cover are not in the node universe, e.g. {example!r} '
                f'({type(example).__name__}, where the universe holds '
                f'{type(node_list[0]).__name__ if node_list else "nothing"}); '
                'a cover read back from JSON holds its node ids as strings'
            )
            raise ValueError(msg)
    return node_list


def comms_dict_to_nodes(communities: Mapping[Any, Sequence[Any]]) -> dict[Any, list[Any]]:
    """Convert community ID -> members to node ID -> community IDs.

    Arguments:
        communities: Dict mapping community ID -> list of node IDs.

    Returns:
        Dict mapping node ID -> list of community IDs.

    """
    nodes_with_comms: dict[Any, list[Any]] = {}

    for comm_id, nodes in communities.items():
        for node in nodes:
            nodes_with_comms.setdefault(node, []).append(comm_id)

    return nodes_with_comms


def nodes_to_comms_dict(nodes_with_comms: Mapping[Any, Sequence[Any]]) -> dict[Any, list[Any]]:
    """Convert node ID -> community IDs to community ID -> members.

    Arguments:
        nodes_with_comms: Dict mapping node ID -> list of community IDs.

    Returns:
        Dict mapping community ID -> list of node IDs.

    """
    communities: dict[Any, list[Any]] = {}

    for node, comms in nodes_with_comms.items():
        for comm_id in comms:
            if comm_id not in communities:
                communities[comm_id] = []
            if node not in communities[comm_id]:
                communities[comm_id].append(node)

    return communities
