"""Three-head relation messages and two reasoning passes from GNN-RAG."""

from math import sqrt

import torch
from torch import nn


class NodeRetriever(nn.Module):
    def __init__(self, dimension, node_types, relation_vectors, hidden=32):
        super().__init__()
        self.register_buffer("relation_vectors", relation_vectors)
        self.relation = nn.Linear(dimension, hidden)
        self.tokens = nn.Linear(dimension, hidden)
        self.instructions = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(3))
        self.types = nn.Embedding(node_types, hidden)
        self.initialize = nn.Linear(hidden, hidden)
        self.updates = nn.ModuleList(nn.Sequential(nn.Linear(4 * hidden, hidden), nn.ReLU()) for _ in range(6))
        self.score = nn.Linear(hidden, 1)

    def forward(self, task):
        graph = task.graph
        tokens = self.tokens(task.tokens)
        previous = torch.zeros_like(tokens[0])
        instructions = []
        for attention in self.instructions:
            weights = ((tokens @ (attention(tokens[0]) + previous)) / sqrt(tokens.shape[1])).softmax(dim=0)
            previous = weights @ tokens
            instructions.append(previous)
        queries = torch.stack(instructions)
        edge_semantics = self.relation(self.relation_vectors)[graph.relations]
        initialized = edge_semantics.new_zeros((len(graph.nodes), edge_semantics.shape[1]))
        initialized.index_add_(0, graph.targets, edge_semantics)
        degree = torch.bincount(graph.targets, minlength=len(graph.nodes)).clamp_min(1)[:, None]
        state = self.types(graph.types) + self.initialize(initialized / degree)
        messages = (edge_semantics[:, None] * queries).relu().flatten(1)
        probability = graph.seed_distribution
        for step, update in enumerate(self.updates):
            if step == 3:
                probability = graph.seed_distribution
            received = messages.new_zeros((len(graph.nodes), messages.shape[1]))
            received.index_add_(0, graph.targets, probability[graph.sources, None] * messages)
            state = update(torch.cat((state, received), dim=1))
            logits = self.score(state).squeeze(-1)
            probability = logits.softmax(dim=0)
        return logits
