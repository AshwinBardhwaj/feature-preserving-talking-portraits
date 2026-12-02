import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from .mesh import edge_matrices


def rotations(f):
    u, _, vt = np.linalg.svd(f)
    u = u.copy()
    u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
    return u @ vt


class Solver:
    def __init__(self, points, triangles, controls, anchors, length, motion_weight=1000., weights=None, metrics=None):
        self.origin = points[0].copy()
        self.p = (points - self.origin) / length
        self.length, self.t, self.controls, self.anchors = length, triangles, controls, anchors
        self.inv = np.linalg.inv(edge_matrices(self.p, triangles))
        areas = np.linalg.det(edge_matrices(self.p, triangles)) / 2
        self.a = areas / areas.sum()
        self.weights = np.ones(len(triangles)) if weights is None else np.asarray(weights)
        if self.weights.shape!=(len(triangles),) or not np.isfinite(self.weights).all() or np.any(self.weights <= 0):
            raise ValueError("Weights must be positive")
        self.metric=np.broadcast_to(np.eye(2),(len(triangles),2,2)).copy() if metrics is None else np.asarray(metrics,dtype=float)
        if (self.metric.shape!=(len(triangles),2,2) or not np.isfinite(self.metric).all()
                or not np.allclose(self.metric,self.metric.transpose(0,2,1),atol=1e-12)
                or np.any(np.linalg.eigvalsh(self.metric)<=0)):
            raise ValueError('Directional stiffness must be symmetric positive definite per triangle')
        self.c = np.array([[-1., -1.], [1., 0.], [0., 1.]])[None] @ self.inv
        self.aw = self.a * self.weights
        self.mu = motion_weight / len(controls)
        local = self.aw[:, None, None] * (self.c @ self.metric @ self.c.transpose(0, 2, 1))
        rows = np.broadcast_to(triangles[:, :, None], local.shape).ravel()
        cols = np.broadcast_to(triangles[:, None, :], local.shape).ravel()
        k = coo_matrix((np.r_[local.ravel(), np.full(len(controls), self.mu)],
                        (np.r_[rows, controls], np.r_[cols, controls])), shape=(len(points), len(points))).tocsc()
        self.free = np.setdiff1d(np.arange(len(points)), anchors)
        self.k = k[self.free][:, self.free]
        self.fixed_rhs = k[self.free][:, anchors] @ self.p[anchors]
        self.factor = splu(self.k)

    def jacobians(self, v):
        return edge_matrices(v, self.t) @ self.inv

    def energy(self, v, targets):
        f = self.jacobians(v)
        residual=f-rotations(f@self.metric)
        return float(np.sum(self.aw[:, None, None] * (residual@self.metric)*residual)
                     + self.mu*np.sum((v[self.controls]-targets)**2))

    def solve(self, targets_pixels, max_iterations=30, initial=None):
        targets = (targets_pixels-self.origin)/self.length
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        v = self.p.copy() if initial is None else (np.asarray(initial)-self.origin)/self.length
        v = v.copy()
        if v.shape != self.p.shape or not np.isfinite(v).all():
            raise ValueError("Invalid initialization")
        v[self.anchors] = self.p[self.anchors]
        if np.min(np.linalg.det(self.jacobians(v))) <= .05:
            raise ValueError("Initialization violates determinant margin")
        history = [self.energy(v, targets)]
        stable, residual, rejected = 0, 0., 0
        status = "iteration_cap"
        for iteration in range(max_iterations):
            r = rotations(self.jacobians(v)@self.metric)
            local_rhs = self.aw[:, None, None] * (self.c @ self.metric @ r.transpose(0, 2, 1))
            rhs = np.zeros_like(v)
            np.add.at(rhs, self.t.ravel(), local_rhs.reshape(-1, 2))
            rhs[self.controls] += self.mu * targets
            b = rhs[self.free]-self.fixed_rhs
            candidate = self.p.copy()
            candidate[self.free] = self.factor.solve(b)
            residual = float(np.linalg.norm(self.k @ candidate[self.free]-b)/max(np.linalg.norm(b), 1e-12))
            accepted = False
            for power in range(11):
                trial = v + (candidate-v) * 2.**(-power)
                energy = self.energy(trial, targets)
                if np.isfinite(trial).all() and np.min(np.linalg.det(self.jacobians(trial))) > .05 and energy <= history[-1]+1e-12:
                    accepted = True
                    break
                rejected += 1
            if not accepted:
                status = "line_search_failed"
                break
            update = np.max(np.linalg.norm(trial-v, axis=1))
            change = abs(energy-history[-1])/max(abs(history[-1]), 1e-12)
            stable = stable+1 if change < 1e-5 and update < 1e-4 else 0
            v = trial
            history.append(energy)
            if stable >= 3:
                status = "converged"
                break
        return v*self.length+self.origin, dict(status=status, iterations=iteration+1,
                    linear_residual=residual, rejected_candidates=rejected, energy=history)
