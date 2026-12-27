"""Generate two-sided tests, linear update tables and a conditional repair plan.

The interface gets a panel of aggregate terminal scores for two independent
job continuations. No raw job embeddings or hidden transition matrices.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Program:
    tests: list  # pairs of continuation words
    update: np.ndarray  # [tool, side, new test, old test]
    measurements: int
    repair: tuple | None  # index, offset, scale if one contrast can be lifted


def prepend(test, tool, side):
    a, b = test
    return ((tool,)+a, b) if side == 0 else (a, (tool,)+b)


def compile_tests(panel, tools, cap=32, tol=1e-8):
    """Close the observable span, including continuations on only ONE operand."""
    tests, rows, measured = [], [], {}

    def observe(test):
        if test not in measured:
            measured[test] = np.asarray(panel(*test), dtype=float)
        return measured[test]

    g = observe(((), ()))
    if (g.ndim != 2 or g.shape[0] != g.shape[1] or
            np.min(np.linalg.eigvalsh(g)) <= tol or not np.allclose(g, g.T)):
        raise ValueError("need independent calibration jobs")
    tests.append(((), ()))
    rows.append(g.ravel())
    edges = {}
    for i, test in enumerate(tests):
        for t in range(tools):
            for side in (0, 1):
                target = prepend(test, t, side)
                y = observe(target).ravel()
                old = np.array(rows).T
                weights = np.linalg.lstsq(old, y, rcond=None)[0]
                if np.linalg.norm(old @ weights-y) > tol:
                    if len(rows) >= cap:
                        raise RuntimeError("insufficient test slots")
                    weights = np.eye(len(rows)+1)[-1]
                    rows.append(y)
                    tests.append(target)
                edges[t, side, i] = weights
    update = np.zeros((tools, 2, len(rows), len(rows)))
    for key, weights in edges.items():
        update[key][:len(weights)] = weights
    repair = None
    if len(rows) == 2:
        y = rows[1].reshape(g.shape)
        c = float((g*y).sum()/(g*g).sum())
        d = y-c*g
        k = d.T @ np.linalg.solve(g, d)
        s = float(np.sqrt(max(0., (g*k).sum()/(g*g).sum())))
        if (s > tol and np.linalg.norm(d+d.T) < tol
                and np.linalg.norm(k-s*s*g) < tol):
            repair = (1, c, s)
    return Program(tests, update, len(measured)*g.size, repair)


def advance(memory, program, job, tool):
    """A job participates as either operand. Its diagonal needs both maps."""
    left, right = program.update[tool]
    memory[:, job, :] = left @ memory[:, job, :]
    memory[:, :, job] = right @ memory[:, :, job]


def validate_or_expand(program, g, h, m, compare, read, *, cap=32, tol=1e-7):
    """For two tools with fixed angles, test and split their shared operator.

    compare(i) returns the scalar score of advancing the two copies by
    different tools. read(i,j) returns the second tool's left-only score.
    A split is implemented only on a spanning set of live jobs.
    """
    from .repair import pivots, recover

    if (len(program.update) != 2 or program.repair is None
            or program.tests != [((), ()), ((0,), ())]):
        raise ValueError("expected a single left-tool repair rule")
    _, c, s = program.repair
    # The first row of each left update describes its score in the test basis.
    a, b = program.update[1, 0, 0]
    c2, s2 = a+b*c, b*s
    if (abs(s2) < tol or abs(c*c+s*s-1) > tol or abs(c2*c2+s2*s2-1) > tol):
        raise ValueError("expected two nontrivial normalized tools")
    z = g + 1j*h
    anchors, passed = [], True
    while np.max(z.diagonal().real, initial=0) > tol:
        i = int(np.argmax(z.diagonal().real))
        anchors.append(i)
        if not np.isclose(compare(i), (c*c2+s*s2)*g[i, i], atol=tol, rtol=0):
            passed = False
            break
        u = z[:, i].copy()/np.sqrt(z[i, i].real)
        z -= np.outer(u, u.conj())
    old = np.stack([g, c*g+s*h])
    if passed:
        return program, old, anchors, []
    base = pivots(g, tol)
    if len(base) != 2*m:
        raise RuntimeError("action mismatch outside a certified spanning archive")
    h2, log = recover(g, m, lambda i, j: (read(i, j)-c2*g[i, j])/s2)
    # Synthesize all remaining word tests inside a basis of original jobs.
    # Rows of L give coordinates of the transformed jobs in this basis.
    ix = np.ix_(base, base)
    gram = g[ix]
    lefts = [np.linalg.solve(gram, matrix[ix].T).T for matrix in (old[1], c2*g+s2*h2)]

    def after(word):
        matrix = np.eye(len(base))
        for t in word:
            matrix = matrix @ lefts[t]
        return matrix

    new = compile_tests(lambda u, v: after(u) @ gram @ after(v).T, 2, cap, tol)
    if new.tests[:2] != program.tests:
        raise ValueError("unstable initial basis")
    coordinates = np.linalg.solve(gram, g[base]).T
    new_mem = np.stack([(coordinates @ after(u)) @ gram @ (coordinates @ after(v)).T
                        for u, v in new.tests])
    return new, new_mem, anchors, log


def factor(program, memory, tol=1e-7):
    """Compile dense test panels to coordinates, charging the actual arrays.

    A shared law uses complex coordinates whose real Gram is the old score.
    After a split use a real basis with one map per tool. No simulator inputs.
    """
    g = memory[0]
    if program.repair is not None:
        _, c, s = program.repair
        z = g + 1j*(memory[1]-c*g)/s
        values, v = np.linalg.eigh(z)
        y = v[:, values > tol]*np.sqrt(values[values > tol])
        # For z_ij=y_i conjugate(y_j), real((c-is)*z) = c*g + s*h.
        phases = program.update[:, 0, 0, :] @ np.array([1., c-1j*s])
        return y, phases
    vals, v = np.linalg.eigh(g)
    x = v[:, vals > tol]*np.sqrt(vals[vals > tol])
    inv = np.linalg.pinv(x)
    maps = np.stack([inv @ np.tensordot(row, memory, axes=1) @ inv.T
                     for row in program.update[:, 0, 0]])
    return x, maps


def transform_rows(x, op):
    return x*op if np.ndim(op) == 0 else x @ op
