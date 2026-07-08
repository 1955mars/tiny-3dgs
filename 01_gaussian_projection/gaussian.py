import numpy as np
from dataclasses import dataclass, field

@dataclass
class Gaussian:
    mu: np.ndarray      # (3,)  - 3d center
    q: np.ndarray       # (4,)  - quaternion (w, x, y, z), unit length
    s: np.ndarray       # (3,)  - scale, one per axis (must be positive)
    alpha: float        # scalar - opacity in (0,1)
    sh: np.ndarray      # (48, ) - spherical harmonics color coefficients


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix"""
    w,x,y,z = q/np.linalg.norm(q) #normalize defensively
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - w*z),     2*(x*z + w*y)],
        [    2*(x*y + w*z), 1 - 2*(x*x + z*z),     2*(y*z - w*x)],
        [    2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])

def build_covariance(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Quaternion + scale → 3×3 PSD covariance matrix."""
    R = quat_to_matrix(q)
    S = np.diag(s)
    return R @ S @ S.T @ R.T

if __name__ == "__main__":
    g = Gaussian(
        mu    = np.array([1.0, 2.0, 3.0]),
        q     = np.array([1.0, 0.0, 0.0, 0.0]),   # identity rotation
        s     = np.array([0.5, 0.3, 0.8]),
        alpha = 0.9,
        sh    = np.zeros(48),
    )

    print("mu:   ", g.mu)
    print("q:    ", g.q)
    print("s:    ", g.s)
    print("alpha:", g.alpha)
    print("sh:   ", g.sh.shape)

    R = quat_to_matrix(g.q)
    print("\nR @ R.T (should be I):\n", np.round(R @ R.T, 6))

    Sigma = build_covariance(g.q, g.s)
    print("\nSigma:\n", Sigma)
    print("Eigenvalues (should be s² =", g.s**2, "):\n", np.linalg.eigvalsh(Sigma))

