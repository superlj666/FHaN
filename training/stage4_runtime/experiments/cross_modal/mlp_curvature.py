"""Analytic cross-entropy derivatives for the bias-free two-layer ReLU head."""

import torch
from torch.nn.functional import cross_entropy

from tnnls_head_curvature import SoftmaxCurvature


def flatten(weights):
    return torch.cat([matrix.flatten() for matrix in weights])


def logits(x, weights):
    first, last = weights
    return (x @ first.T).relu() @ last.T


class MlpPoint:
    def __init__(self, x, y, weights, ridge):
        self.x, self.y, self.weights, self.ridge = x, y, weights, ridge
        hidden = x @ weights[0].T
        self.mask = hidden > 0
        self.hidden = hidden.relu()
        self.scores = self.hidden @ weights[1].T
        self.p = self.scores.softmax(dim=-1)

    def residual(self, labels):
        scores = self.p.clone()
        scores.scatter_add_(1, labels[:, None], -torch.ones_like(scores[:, :1]))
        return scores / len(labels)

    def pull(self, value):
        hidden = (value @ self.weights[1]) * self.mask
        return hidden.transpose(-1, -2) @ self.x, value.transpose(-1, -2) @ self.hidden

    def gradient(self, labels=None):
        return self.pull(self.residual(self.y if labels is None else labels))

    def softmax_hvp(self, score):
        return self.p * (score - (score * self.p).sum(dim=-1, keepdim=True)) / len(self.x)

    def loss_hvp(self, vector):
        first, last = (part.reshape(*vector.shape[:-1], *w.shape) for part, w in
                       zip(vector.split([w.numel() for w in self.weights], dim=-1), self.weights))
        hidden = (self.x @ first.transpose(-1, -2)) * self.mask
        score = hidden @ self.weights[1].T + self.hidden @ last.transpose(-1, -2)
        gauss_first, gauss_last = self.pull(self.softmax_hvp(score))
        # The joint Hessian has mixed-layer terms even though each principal block is PSD.
        residual = self.residual(self.y)
        return torch.cat(((gauss_first + ((residual @ last) * self.mask).transpose(-1, -2) @ self.x).flatten(-2),
                          (gauss_last + residual.T @ hidden).flatten(-2)), dim=-1)

    def objective(self, weights):
        return cross_entropy(logits(self.x, weights), self.y) + self.ridge / 2 * sum(w.square().sum() for w in weights)

    def blocks(self):
        return FirstBlock(self), SoftmaxCurvature(self.hidden, self.y, self.weights[1], self.ridge)


class FirstBlock:
    def __init__(self, point):
        self.point = point
        self.w = point.weights[0]
        self.ridge = point.ridge

    def loss_gradient(self):
        return self.point.gradient()[0]

    def matvec(self, vector):
        point = self.point
        hidden = (point.x @ vector.T) * point.mask
        return point.pull(point.softmax_hvp(hidden @ point.weights[1].T))[0] + self.ridge * vector

    def columns(self, indices):
        point = self.point
        rows, cols = indices // self.w.shape[1], indices % self.w.shape[1]
        hidden = (point.x[:, cols] * point.mask[:, rows]).T
        score = hidden[:, :, None] * point.weights[1].T[rows][:, None, :]
        return point.pull(point.softmax_hvp(score))[0].flatten(1)
