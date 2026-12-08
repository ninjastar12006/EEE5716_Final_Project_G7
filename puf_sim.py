"""
Simple delay-based PUF simulator (Project 2). Needs only NumPy.

This is the standard additive delay model used in the PUF modeling literature
(Lim 2004; Ruehrmair et al. 2010). Use it to create your OWN simulated PUFs for
debugging and for extra experiments. The datasets in data/ were created with
the same model but with secret seeds, so you cannot recover their weights from
this file.

Conventions
-----------
* A challenge is a vector of n bits c[0..n-1] in {0,1}; c[0] drives the first
  stage (the stage closest to the input).
* The parity (phi) feature vector of a challenge has n+1 entries:
      phi[i] = prod_{j=i}^{n-1} (1 - 2*c[j])   for i = 0..n-1
      phi[n] = 1                                (constant bias term)
* An arbiter PUF has weights w (length n+1). Its delay difference is
      delta = w . phi(c) + noise
  and the response bit is 1 when delta < 0 and 0 otherwise.
* A k-XOR arbiter PUF XORs the response bits of k independent arbiter PUFs
  that receive the same challenge.
* A (k_up, k_down) interpose PUF (Nguyen et al. 2019) feeds the response of an
  upper k_up-XOR PUF into the middle of the challenge of a lower k_down-XOR PUF
  with n+1 stages.

Example
-------
    import numpy as np
    from puf_sim import XorArbiterPUF, random_challenges
    puf = XorArbiterPUF(n=64, k=3, seed=1, noisiness=0.02)
    C = random_challenges(10000, 64, seed=2)
    r = puf.eval(C)            # one noisy measurement per challenge
    r_stable = puf.eval(C, noisy=False)
"""
import numpy as np


def random_challenges(N, n, seed=None):
    """N uniformly random challenges of n bits, dtype uint8, values 0/1."""
    return np.random.default_rng(seed).integers(0, 2, size=(N, n), dtype=np.uint8)


def phi(C):
    """Parity feature transform. C: (N, n) array of 0/1. Returns (N, n+1) float32."""
    s = 1 - 2 * C.astype(np.int8)
    p = np.cumprod(s[:, ::-1], axis=1)[:, ::-1]
    return np.hstack([p, np.ones((C.shape[0], 1), dtype=np.int8)]).astype(np.float32)


class XorArbiterPUF:
    """k-XOR arbiter PUF with n stages. k = 1 gives a plain arbiter PUF."""

    def __init__(self, n=64, k=1, seed=None, noisiness=0.0):
        rng = np.random.default_rng(seed)
        self.n, self.k = n, k
        self.W = rng.normal(0.0, 1.0, size=(k, n + 1)).astype(np.float32)
        # noise standard deviation, relative to the spread of delta
        self.noise_sd = noisiness * np.sqrt(n + 1)
        self._rng = np.random.default_rng(None if seed is None else seed + 7919)

    def delays(self, C):
        """Noise-free delay differences, shape (N, k)."""
        return phi(C) @ self.W.T

    def eval(self, C, noisy=True, chunk=200000):
        out = np.empty(C.shape[0], dtype=np.uint8)
        for i in range(0, C.shape[0], chunk):
            D = self.delays(C[i:i + chunk])
            if noisy and self.noise_sd > 0:
                D = D + self._rng.normal(0.0, self.noise_sd, size=D.shape)
            out[i:i + chunk] = (np.prod(np.sign(D), axis=1) < 0).astype(np.uint8)
        return out


class InterposePUF:
    """(k_up, k_down) interpose PUF. The upper response is inserted at position `pos`."""

    def __init__(self, n=64, k_up=1, k_down=4, seed=None, noisiness=0.0, pos=None):
        rng = np.random.default_rng(seed)
        self.n = n
        self.pos = n // 2 if pos is None else pos
        self.up = XorArbiterPUF(n, k_up, int(rng.integers(2**31)), noisiness)
        self.down = XorArbiterPUF(n + 1, k_down, int(rng.integers(2**31)), noisiness)

    def eval(self, C, noisy=True):
        r_up = self.up.eval(C, noisy)
        C2 = np.hstack([C[:, :self.pos], r_up[:, None], C[:, self.pos:]])
        return self.down.eval(C2, noisy)


def pack(C):
    """Store 0/1 challenges compactly (8 challenge bits per byte)."""
    return np.packbits(C, axis=1)


def unpack(P, n):
    """Inverse of pack()."""
    return np.unpackbits(P, axis=1)[:, :n]
