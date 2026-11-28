# -*- coding: utf-8 -*-
"""Lycoris Radiata (彼岸花) en 3D ASCII qui tourne, style ascii.live. Ctrl+C pour quitter."""
import math, os, shutil, sys, time
import numpy as np

os.system("")  # active les sequences ANSI sous Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RAMP = ".,-~:;=!*#$@"
FPS = 30
# couleurs de base par partie : tige, petale, etamine, anthere, coeur
BASE = np.array([(70, 175, 65), (235, 30, 45), (255, 85, 95), (255, 195, 95), (170, 20, 35)], float)
LIGHT = np.array([-0.5, 0.7, -0.6]); LIGHT /= np.linalg.norm(LIGHT)
RNG = np.random.default_rng(3)
JIT = RNG.uniform(-1, 1, (64, 16))  # variations fixes par fleur/petale


def norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def basis(a):
    t = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u1 = norm(np.cross(a, t)); u2 = np.cross(a, u1)
    return u1, u2


def sphere(c, r, n, part, P, N, C):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** 0.5) * i
    d = np.stack([np.cos(th) * np.sin(phi), np.cos(phi), np.sin(th) * np.sin(phi)], 1)
    P.append(c + r * d); N.append(d); C.append(np.full(n, part))


def build(b, bs):
    P, N, C = [], [], []
    # --- tige (cylindre legerement courbe, sans feuilles) ---
    y = np.linspace(-2.1, 0, 140); th = np.linspace(0, 2 * math.pi, 36, endpoint=False)
    cx = 0.10 * np.sin(y * 1.1)
    Y, T = np.meshgrid(y, th, indexing="ij")
    X0 = np.repeat(cx[:, None], len(th), 1)
    n = np.stack([np.cos(T), np.zeros_like(T), np.sin(T)], -1).reshape(-1, 3)
    p = np.stack([X0 + 0.065 * np.cos(T), Y, 0.065 * np.sin(T)], -1).reshape(-1, 3)
    sphere(np.zeros(3), 0.13, 150, 4, P, N, C)

    up = np.array([0.0, 1.0, 0.0])
    nflo = 6
    for k in range(nflo):
        phi = 2 * math.pi * k / nflo + 0.25 * JIT[k, 0]
        e = math.radians(28 + 10 * JIT[k, 1])
        a = np.array([math.cos(e) * math.cos(phi), math.sin(e), math.cos(e) * math.sin(phi)])
        B = a * 0.22
        u1, u2 = basis(a)

        # --- 6 petales etroits, ondules, tres recourbes ---
        for j in range(6):
            psi = 2 * math.pi * j / 6 + 0.3 * JIT[k, 2]
            r = math.cos(psi) * u1 + math.sin(psi) * u2
            s = np.linspace(0, 1, 70)[:, None]
            alpha = math.radians(12 + 40 * b) + math.radians(165) * b * s ** 1.5
            dirs = np.cos(alpha) * a + np.sin(alpha) * r
            L = 0.95 * (0.3 + 0.7 * b) * (1 + 0.08 * JIT[k, 3 + j])
            pos = B + np.cumsum(dirs, 0) * L / len(s) - dirs[0] * L / len(s)
            side = norm(np.cross(a, r))
            nrm = norm(np.cross(dirs, side))
            w = 0.085 * np.sin(math.pi * np.clip(s, 0.02, 0.98)) ** 0.6
            wave = 0.035 * b * np.sin(s * 16 + j)
            v = np.linspace(-1, 1, 11)[None, :, None]
            pts = (pos[:, None, :] + v * w[:, None, :] * side
                   + (wave[:, None, :] + 0.5 * w[:, None, :] * v ** 2) * nrm[:, None, :])
            nn = norm(nrm[:, None, :] - 0.9 * v * side + 0 * pts)
            P.append(pts.reshape(-1, 3)); N.append(nn.reshape(-1, 3)); C.append(np.full(pts.shape[0] * pts.shape[1], 1))

        # --- 6 longues etamines arquees vers le haut ---
        if bs > 0.02:
            for m in range(6):
                psi = 2 * math.pi * (m + 0.5) / 6
                r = math.cos(psi) * u1 + math.sin(psi) * u2
                s = np.linspace(0, 1, 60)[:, None]
                d0 = norm(a + 0.35 * r - 0.25 * up)
                kk = 0.85 * s ** 1.8
                dirs = norm((1 - kk) * d0 + kk * up)
                L = 1.7 * bs * (1 + 0.1 * JIT[k + 8, m])
                pos = B + np.cumsum(dirs, 0) * L / len(s)
                e1 = norm(np.cross(dirs, r)); e2 = np.cross(dirs, e1)
                ang = np.linspace(0, 2 * math.pi, 6, endpoint=False)[None, :, None]
                ring = np.cos(ang) * e1[:, None, :] + np.sin(ang) * e2[:, None, :]
                pts = pos[:, None, :] + 0.014 * ring
                P.append(pts.reshape(-1, 3)); N.append(ring.reshape(-1, 3)); C.append(np.full(pts.shape[0] * 6, 2))
                if bs > 0.5:
                    sphere(pos[-1], 0.04, 40, 3, P, N, C)
    return np.concatenate(P), np.concatenate(N), np.concatenate(C)


FIT = None


def render(P, N, C, A, W, H):
    global FIT
    if FIT is None:
        full = build(1, 1)[0]
        FIT = (full[:, 1].min(), full[:, 1].max(), np.hypot(full[:, 0], full[:, 2]).max())
    ca, sa = math.cos(A), math.sin(A)
    tilt = 0.28; ct, st = math.cos(tilt), math.sin(tilt)
    R = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]]) @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    p = P @ R.T; n = N @ R.T
    D = 8.0
    ylo, yhi, rad = FIT
    p[:, 1] -= (ylo + yhi) / 2
    z = p[:, 2] + D
    K = min((H - 1) / ((yhi - ylo) * 1.12), (W - 2) / 2 / (2 * rad * 1.12)) * D
    f = K / z
    sx = np.round(W / 2 + 2 * f * p[:, 0]).astype(int)
    sy = np.round(H / 2 - f * p[:, 1]).astype(int)
    ok = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
    view = -(p + np.array([0, 0, D]))
    flip = np.einsum("ij,ij->i", n, view) < 0
    n[flip] *= -1
    lum = n @ LIGHT
    l = np.clip(0.5 * lum + 0.5, 0, 1) ** 1.3
    sx, sy, z, l, c = sx[ok], sy[ok], z[ok], l[ok], C[ok]
    idx = sy * W + sx
    order = np.lexsort((z, idx))
    idx, l, c = idx[order], l[order], c[order]
    first = np.concatenate([[True], idx[1:] != idx[:-1]])
    idx, l, c = idx[first], l[first], c[first]

    chars = np.full(W * H, " ", dtype="<U1")
    li = (l * (len(RAMP) - 1)).astype(int)
    chars[idx] = np.array(list(RAMP))[li]
    shade = np.full(W * H, -1); shade[idx] = li
    part = np.full(W * H, -1); part[idx] = c

    out = ["\x1b[H"]
    last = None
    for y in range(H):
        row = []
        for x in range(y * W, (y + 1) * W):
            key = (part[x], shade[x])
            if part[x] >= 0 and key != last:
                col = BASE[part[x]] * (0.3 + 0.7 * shade[x] / (len(RAMP) - 1))
                row.append("\x1b[38;2;%d;%d;%dm" % tuple(col.astype(int)))
                last = key
            row.append(chars[x])
        out.append("".join(row))
    return "\n".join(out)


def main():
    sys.stdout.write("\x1b[?25l\x1b[0m\x1b[2J")
    t0 = time.time(); cache = None; size_prev = None
    try:
        while True:
            now = time.time(); t = now - t0
            sz = shutil.get_terminal_size((120, 45))
            W, H = sz.columns - 1, sz.lines - 1
            if (W, H) != size_prev:
                sys.stdout.write("\x1b[2J"); size_prev = (W, H)
            b, bs = smooth(t / 4.0), smooth((t - 1.5) / 4.0)
            if cache is None or b < 1 or bs < 1:
                model = build(b, bs)
                if b >= 1 and bs >= 1:
                    cache = model
            else:
                model = cache
            sys.stdout.write(render(*model, t * 0.55, W, H))
            sys.stdout.flush()
            time.sleep(max(0, 1 / FPS - (time.time() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[2J\x1b[H\x1b[?25h"); sys.stdout.flush()


if __name__ == "__main__":
    main()
