"""Explicit mesh graphs. Connectivity is data, never inferred inside a model."""

from typing import Any, NamedTuple
import jax.numpy as jnp
import numpy as np


class Graph(NamedTuple):
    nodes: Any
    senders: Any
    receivers: Any
    edges: Any
    globals: Any
    node_graph: Any


def as_graph(graph, dtype=None):
    return Graph(
        jnp.asarray(graph.nodes, dtype),
        jnp.asarray(graph.senders),
        jnp.asarray(graph.receivers),
        jnp.asarray(graph.edges, dtype),
        jnp.asarray(graph.globals, dtype),
        jnp.asarray(graph.node_graph),
    )


def validate_graph(graph):
    """Host-side validation; call before entering JIT."""
    nodes, senders, receivers, edges, glob, membership = map(np.asarray, graph)
    if nodes.ndim != 2 or len(nodes) == 0 or edges.ndim != 2 or glob.ndim != 2:
        raise ValueError("Graph nodes, edges and globals must be matrices; nodes nonempty")
    if senders.ndim != 1 or receivers.shape != senders.shape or len(edges) != len(senders):
        raise ValueError("One sender, receiver and feature row required per edge")
    if membership.shape != (len(nodes),):
        raise ValueError("One graph membership index required per node")
    for indices, size in ((senders, len(nodes)), (receivers, len(nodes)), (membership, len(glob))):
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Graph indices must be integers")
        if np.any(indices < 0) or np.any(indices >= size):
            raise ValueError("Graph index out of bounds")
    if np.any(membership[senders] != membership[receivers]):
        raise ValueError("Edges cannot connect different graphs")
    if not all(np.isfinite(x).all() for x in (nodes, edges, glob)):
        raise ValueError("Graph features must be finite")


def batch_graphs(graphs):
    """Concatenate graphs as disconnected components, preserving graph-level features."""
    graphs = list(graphs)
    if not graphs:
        raise ValueError("At least one graph required")
    for graph in graphs:
        validate_graph(graph)
    parts: list[list[Any]] = [[] for _ in range(6)]
    node_offset = graph_offset = 0
    for graph in graphs:
        values = (
            graph.nodes,
            graph.senders + node_offset,
            graph.receivers + node_offset,
            graph.edges,
            graph.globals,
            graph.node_graph + graph_offset,
        )
        for part, value in zip(parts, values):
            part.append(value)
        node_offset += len(graph.nodes)
        graph_offset += len(graph.globals)
    return Graph(*(jnp.concatenate(part, axis=0) for part in parts))


def input_array(value, dtype=None):
    return as_graph(value, dtype) if isinstance(value, Graph) else jnp.asarray(value, dtype)


def sample_count(value):
    return len(value.nodes) if isinstance(value, Graph) else len(value)
