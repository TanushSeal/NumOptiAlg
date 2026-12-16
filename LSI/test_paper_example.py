"""Check build_matrix against the paper's worked example: Table 2 titles -> Table 3 matrix."""
import numpy as np

from build_matrix import normalize, term_document_matrix

TITLES = [  # Table 2, B1..B17
    "A Course on Integral Equations",
    "Attractors for Semigroups and Evolution Equations",
    "Automatic Differentiation of Algorithms: Theory, Implementation, and Application",
    "Geometrical Aspects of Partial Differential Equations",
    "Ideals, Varieties, and Algorithms - An Introduction to Computational Algebraic Geometry and Commutative Algebra",
    "Introduction to Hamiltonian Dynamical Systems and the N-Body Problem",
    "Knapsack Problems: Algorithms and Computer Implementations",
    "Methods of Solving Singular Systems of Ordinary Differential Equations",
    "Nonlinear Systems",
    "Ordinary Differential Equations",
    "Oscillation Theory for Neutral Differential Equations with Delay",
    "Oscillation Theory of Delay Differential Equations",
    "Pseudodifferential Operators and Nonlinear Partial Differential Equations",
    "Sinc Methods for Quadrature and Differential Equations",
    "Stability of Stochastic Differential Equations with Respect to Semi-Martingales",
    "The Boundary Integral Approach to Static and Dynamic Contact Problems",
    "The Double Mellin-Barnes Type Integrals and Their Applications to Convolution Theory",
]

TABLE_3 = {  # 16 x 17 term-document matrix from the paper
    "algorithms":     "0 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 0",
    "application":    "0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1",
    "delay":          "0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 0 0",
    "differential":   "0 0 0 1 0 0 0 1 0 1 1 1 1 1 1 0 0",
    "equations":      "1 1 0 1 0 0 0 1 0 1 1 1 1 1 1 0 0",
    "implementation": "0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 0 0",
    "integral":       "1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1",
    "introduction":   "0 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0",
    "methods":        "0 0 0 0 0 0 0 1 0 0 0 0 0 1 0 0 0",
    "nonlinear":      "0 0 0 0 0 0 0 0 1 0 0 0 1 0 0 0 0",
    "ordinary":       "0 0 0 0 0 0 0 1 0 1 0 0 0 0 0 0 0",
    "oscillation":    "0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 0 0",
    "partial":        "0 0 0 1 0 0 0 0 0 0 0 0 1 0 0 0 0",
    "problem":        "0 0 0 0 0 1 1 0 0 0 0 0 0 0 0 1 0",
    "systems":        "0 0 0 0 0 1 0 1 1 0 0 0 0 0 0 0 0",
    "theory":         "0 0 1 0 0 0 0 0 0 0 1 1 0 0 0 0 1",
}

def test_table_3():
    A, terms, kept = term_document_matrix(TITLES)
    assert A.shape == (16, 17), A.shape
    assert kept == list(range(17))
    dense = A.toarray()
    keys = [normalize(t) for t in terms]  # compare merged forms: 'problems' == 'problem'
    for term, row in TABLE_3.items():
        assert normalize(term) in keys, f"missing term {term!r}; got {terms}"
        np.testing.assert_array_equal(dense[keys.index(normalize(term))], np.array(row.split(), dtype=float),
                                      err_msg=term)


if __name__ == "__main__":
    test_table_3()
    print("OK: 16 x 17 matrix matches Table 3 of the paper")
