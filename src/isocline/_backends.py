"""Hardware backends for Isocline: C++20/OpenMP (on-demand cached), optional CUDA/PyTorch, and NumPy."""
from __future__ import annotations
import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import warnings
import numpy as np
import scipy.special as special

_CPP_LIB = None
_CPP_TRIED = False


def _find_cxx_compilers() -> list[str]:
    cands = []
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        cands.append(env_cxx)
    for name in ("g++", "clang++", "c++"):
        p = shutil.which(name)
        if p and p not in cands:
            cands.append(p)
    return cands


def _cache_dir() -> str:
    base = os.environ.get("ISOCLINE_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME")
    if base:
        d = os.path.join(base, "isocline")
    else:
        home = os.path.expanduser("~")
        if home and os.path.isdir(home) and os.access(home, os.W_OK):
            d = os.path.join(home, ".cache", "isocline")
        else:
            d = os.path.join(tempfile.gettempdir(), "isocline_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _load_cpp_lib():
    global _CPP_LIB, _CPP_TRIED
    if _CPP_TRIED:
        return _CPP_LIB
    _CPP_TRIED = True

    here = os.path.dirname(os.path.abspath(__file__))
    cpp_path = os.path.join(here, "_core_cpp.cpp")
    if not os.path.exists(cpp_path):
        return None

    with open(cpp_path, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    compilers = _find_cxx_compilers()
    cache = _cache_dir()
    so_path = None

    for cxx in compilers:
        cxx_tag = hashlib.sha256(cxx.encode("utf-8")).hexdigest()[:8]
        cand_so = os.path.join(cache, f"libisocline_{src_hash}_{cxx_tag}.so")
        if os.path.exists(cand_so):
            so_path = cand_so
            break
        # Try OpenMP first, then graceful single-threaded C++20 (e.g. Apple clang++)
        tmp_so = f"{cand_so}.{os.getpid()}.tmp"
        compiled = False
        # Include compiler's sibling ../lib as rpath only if it exists (handles conda/homebrew toolchains cleanly)
        cxx_dir = os.path.dirname(os.path.realpath(cxx))
        sib_lib = os.path.abspath(os.path.join(cxx_dir, "..", "lib"))
        rpath_flags = [f"-Wl,-rpath,{sib_lib}", f"-L{sib_lib}"] if os.path.isdir(sib_lib) else []
        for omp_flags in (["-fopenmp"], []):
            cmd = [cxx, "-O3", "-std=c++20", *omp_flags, "-shared", "-fPIC", cpp_path, "-o", tmp_so, *rpath_flags]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                os.replace(tmp_so, cand_so)
                so_path = cand_so
                compiled = True
                break
            except Exception:
                if os.path.exists(tmp_so):
                    try:
                        os.remove(tmp_so)
                    except OSError:
                        pass
        if compiled:
            break

    if so_path and os.path.exists(so_path):
        try:
            lib = ctypes.CDLL(so_path)
            c_dbl_p = ctypes.POINTER(ctypes.c_double)
            c_i32_p = ctypes.POINTER(ctypes.c_int32)
            c_i64_p = ctypes.POINTER(ctypes.c_int64)

            lib.solve_firth_qlf_c.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
                c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
            ]
            lib.solve_paired_firth_qlf_c.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
                c_dbl_p, c_dbl_p,
                c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
            ]
            lib.expected_deviance_moments_c.argtypes = [
                ctypes.c_int64, ctypes.c_int64, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
            ]
            lib.pairwise_shifts_c.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_i32_p, c_dbl_p, c_dbl_p,
            ]
            lib.accumulate_csr_strata_c.argtypes = [
                ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int64,
                c_dbl_p, c_i32_p, c_i64_p, c_i32_p, c_i32_p, c_dbl_p,
                c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_i64_p,
            ]
            _CPP_LIB = lib
        except OSError as exc:
            warnings.warn(f"Failed to load compiled Isocline C++ library ({exc}); using NumPy backend.", RuntimeWarning)
            _CPP_LIB = None
    return _CPP_LIB


def cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_backend(backend: str = "auto") -> str:
    b = backend.lower()
    if b == "auto":
        return "cpp" if _load_cpp_lib() is not None else "numpy"
    if b == "cpp":
        if _load_cpp_lib() is None:
            raise RuntimeError("C++20/OpenMP backend requested but could not compile/load libisocline.")
        return "cpp"
    if b == "cuda":
        if not cuda_available():
            raise RuntimeError("CUDA backend requested but PyTorch with CUDA is not available.")
        return "cuda"
    if b == "numpy":
        return "numpy"
    raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpp', 'cuda', or 'numpy'.")


def _orthonormalize_design(X: np.ndarray, X0: np.ndarray):
    """Exact block-QR orthonormalization X = Q @ R (X0 = Q0 @ R0) for condition number 1.0!

    Guarantees exact invariance to arbitrary affine shifts (e.g. year 2019..2023 vs centered)
    and extreme column rescalings (1e-12..1e+12) in 6-8 Newton iterations.
    """
    D, p = X.shape
    p0 = X0.shape[1]
    X1 = X[:, p0:]
    Q0, R0 = np.linalg.qr(X0, mode="reduced")
    M01 = Q0.T @ X1
    X1_orth = X1 - Q0 @ M01
    Q1, R1 = np.linalg.qr(X1_orth, mode="reduced")
    # Scale Q by sqrt(D) so columns have O(1) entry magnitudes matching natural log-rate units
    s = np.sqrt(float(D))
    Q = np.hstack([Q0, Q1]) * s
    Q0_s = Q[:, :p0]
    R = np.zeros((p, p), dtype=np.float64)
    R[:p0, :p0] = R0 / s
    R[:p0, p0:] = M01 / s
    R[p0:, p0:] = R1 / s
    return Q, Q0_s, R


def _nb_quasi_deviance_np(C, mu, kappa, phi):
    mu_s = np.maximum(mu, 1e-12)
    k_s = np.maximum(kappa, 1e-12)
    p_s = np.maximum(phi, 1e-8)
    r = k_s / p_s
    t1 = np.where(C > 0, C * np.log(np.maximum(C, 1e-300) / mu_s), 0.0)
    t2 = (C + r) * np.log((C + r) / (mu_s + r))
    return np.maximum(0.0, 2.0 * (t1 - t2) / k_s)


def solve_firth_qlf(C, L, k, phi, X, X0, max_iter: int = 25, backend: str = "auto"):
    """Dispatch Full-p Heinze-Schemper Firth QLF IRLS with exact internal column scaling."""
    b = resolve_backend(backend)
    D, G = C.shape
    p = X.shape[1]
    p0 = X0.shape[1]
    Xs, X0s, R_mat = _orthonormalize_design(X, X0)

    if b == "cpp":
        lib = _load_cpp_lib()
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        Cc = np.ascontiguousarray(C, dtype=np.float64)
        Lc = np.ascontiguousarray(L, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        Xc = np.ascontiguousarray(Xs, dtype=np.float64)
        X0c = np.ascontiguousarray(X0s, dtype=np.float64)

        beta_o = np.empty((p, G), dtype=np.float64)
        mu_o = np.empty((D, G), dtype=np.float64)
        w_o = np.empty((D, G), dtype=np.float64)
        h_o = np.empty((D, G), dtype=np.float64)
        finv_o = np.empty((G, p, p), dtype=np.float64)
        dev_o = np.empty((D, G), dtype=np.float64)
        dd_o = np.empty(G, dtype=np.float64)

        lib.solve_firth_qlf_c(
            D, G, p, p0, max_iter,
            Cc.ctypes.data_as(c_dbl_p), Lc.ctypes.data_as(c_dbl_p), kc.ctypes.data_as(c_dbl_p),
            phic.ctypes.data_as(c_dbl_p), Xc.ctypes.data_as(c_dbl_p), X0c.ctypes.data_as(c_dbl_p),
            beta_o.ctypes.data_as(c_dbl_p), mu_o.ctypes.data_as(c_dbl_p), w_o.ctypes.data_as(c_dbl_p),
            h_o.ctypes.data_as(c_dbl_p), finv_o.ctypes.data_as(c_dbl_p), dev_o.ctypes.data_as(c_dbl_p),
            dd_o.ctypes.data_as(c_dbl_p),
        )
        res = {"beta": beta_o, "mu": mu_o, "w": w_o, "h": h_o, "Finv": finv_o, "dev": dev_o, "delta_D": dd_o}
    elif b == "cuda":
        res = _solve_firth_qlf_cuda(C, L, k, phi, Xs, X0s, max_iter)
    else:
        res = _solve_firth_qlf_numpy(C, L, k, phi, Xs, X0s, max_iter)

    # Transform beta and Finv back from orthonormal Q coordinates to original X coordinates via R^{-1}
    R_inv = np.linalg.solve(R_mat, np.eye(p, dtype=np.float64))
    res["beta"] = R_inv @ res["beta"]
    res["Finv"] = np.einsum("ij,gjk,lk->gil", R_inv, res["Finv"], R_inv)
    return res


def _solve_firth_qlf_numpy(C, L, k, phi, X, X0, max_iter: int = 25):
    D, G = C.shape
    p = X.shape[1]
    log_L = np.log(np.maximum(L, 1e-12))[:, None]
    y0 = np.log((C + 0.5 * k[:, None]) / np.maximum(L, 1e-12)[:, None])

    def _irls(X_fit):
        pf = X_fit.shape[1]
        beta = np.linalg.lstsq(X_fit, y0, rcond=None)[0]
        for _ in range(max_iter):
            eta = np.clip(log_L + X_fit @ beta, -25.0, 25.0)
            mu = np.exp(eta)
            denom = np.maximum(k[:, None] + phi * mu, 1e-12)
            w = mu / denom
            F_full = np.einsum("di,dj,dg->gij", X, X, w)
            tr_f = np.maximum(1e-12 * np.trace(F_full, axis1=1, axis2=2) / p, 1e-15)
            F_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
            F_inv = np.linalg.inv(F_full)
            h_full = np.clip(w * np.einsum("di,gij,dj->dg", X, F_inv, X), 0.0, 0.999)
            score_d = (C - mu) / denom + 0.5 * h_full * (k[:, None] / denom)
            if pf == p:
                F_fit_inv = F_inv
            else:
                F_fit = np.einsum("di,dj,dg->gij", X_fit, X_fit, w)
                tr_0 = np.maximum(1e-12 * np.trace(F_fit, axis1=1, axis2=2) / pf, 1e-15)
                F_fit[:, np.arange(pf), np.arange(pf)] += tr_0[:, None]
                F_fit_inv = np.linalg.inv(F_fit)
            grad = X_fit.T @ score_d
            step = np.einsum("gij,jg->ig", F_fit_inv, grad)
            ms = np.max(np.abs(step), axis=0, keepdims=True)
            damp = np.where(ms > 2.0, 2.0 / np.maximum(ms, 1e-12), 1.0)
            beta = beta + step * damp
            if float(np.max(np.abs(step * damp))) < 1e-10:
                break
        eta = np.clip(log_L + X_fit @ beta, -25.0, 25.0)
        mu = np.exp(eta)
        denom = np.maximum(k[:, None] + phi * mu, 1e-12)
        w = mu / denom
        F_full = np.einsum("di,dj,dg->gij", X, X, w)
        tr_f = np.maximum(1e-12 * np.trace(F_full, axis1=1, axis2=2) / p, 1e-15)
        F_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
        _, logdet = np.linalg.slogdet(F_full)
        F_inv = np.linalg.inv(F_full)
        h_full = np.clip(w * np.einsum("di,gij,dj->dg", X, F_inv, X), 0.0, 0.999)
        dev = _nb_quasi_deviance_np(C, mu, k[:, None], phi)
        Dstar = np.sum(dev, axis=0) - logdet
        return beta, mu, w, h_full, F_inv, dev, Dstar

    beta_f, mu_f, w_f, h_f, finv_f, dev_f, Dstar_f = _irls(X)
    _, _, _, _, _, _, Dstar_0 = _irls(X0)
    return {
        "beta": beta_f, "mu": mu_f, "w": w_f, "h": h_f,
        "Finv": finv_f, "dev": dev_f, "delta_D": np.maximum(0.0, Dstar_0 - Dstar_f),
    }


def _solve_firth_qlf_cuda(C, L, k, phi, X, X0, max_iter: int = 25):
    import torch
    dev = torch.device("cuda")
    D, G = C.shape
    p = X.shape[1]
    p0 = X0.shape[1]

    Xt = torch.as_tensor(X, dtype=torch.float64, device=dev)
    X0t = torch.as_tensor(X0, dtype=torch.float64, device=dev)
    Lt = torch.as_tensor(np.maximum(L, 1e-12), dtype=torch.float64, device=dev)
    kt = torch.as_tensor(k, dtype=torch.float64, device=dev)
    log_Lt = torch.log(Lt).unsqueeze(1)
    pinv_X = torch.linalg.pinv(Xt)
    pinv_X0 = torch.linalg.pinv(X0t)
    eye_p = torch.eye(p, dtype=torch.float64, device=dev).unsqueeze(0)
    eye_p0 = torch.eye(p0, dtype=torch.float64, device=dev).unsqueeze(0)

    blk = 4096
    beta_o = np.empty((p, G), dtype=np.float64)
    mu_o = np.empty((D, G), dtype=np.float64)
    w_o = np.empty((D, G), dtype=np.float64)
    h_o = np.empty((D, G), dtype=np.float64)
    finv_o = np.empty((G, p, p), dtype=np.float64)
    dev_o = np.empty((D, G), dtype=np.float64)
    dd_o = np.empty(G, dtype=np.float64)

    def _dev_t(Ct, mut, kt_col, phit):
        mu_s = torch.clamp(mut, min=1e-12)
        k_s = torch.clamp(kt_col, min=1e-12)
        p_s = torch.clamp(phit, min=1e-8)
        r = k_s / p_s
        t1 = torch.where(Ct > 0, Ct * torch.log(torch.clamp(Ct, min=1e-300) / mu_s), torch.zeros_like(Ct))
        t2 = (Ct + r) * torch.log((Ct + r) / (mu_s + r))
        return torch.clamp(2.0 * (t1 - t2) / k_s, min=0.0)

    def _irls_t(Ct, phit, X_fit, pinv_fit, eye_fit):
        pf = X_fit.shape[1]
        y0 = torch.log((Ct + 0.5 * kt.unsqueeze(1)) / Lt.unsqueeze(1))
        beta = pinv_fit @ y0
        for _ in range(max_iter):
            eta = torch.clamp(log_Lt + X_fit @ beta, -25.0, 25.0)
            mu = torch.exp(eta)
            denom = torch.clamp(kt.unsqueeze(1) + phit * mu, min=1e-12)
            w = mu / denom
            F_full = torch.einsum("di,dj,dg->gij", Xt, Xt, w)
            tr_f = torch.clamp(1e-12 * torch.diagonal(F_full, dim1=1, dim2=2).sum(dim=1) / p, min=1e-15)
            F_full = F_full + tr_f[:, None, None] * eye_p
            F_inv = torch.linalg.inv(F_full)
            h_full = torch.clamp(w * torch.einsum("di,gij,dj->dg", Xt, F_inv, Xt), 0.0, 0.999)
            score_d = (Ct - mu) / denom + 0.5 * h_full * (kt.unsqueeze(1) / denom)
            if pf == p:
                F_fit_inv = F_inv
            else:
                F_fit = torch.einsum("di,dj,dg->gij", X_fit, X_fit, w)
                tr_0 = torch.clamp(1e-12 * torch.diagonal(F_fit, dim1=1, dim2=2).sum(dim=1) / pf, min=1e-15)
                F_fit = F_fit + tr_0[:, None, None] * eye_fit
                F_fit_inv = torch.linalg.inv(F_fit)
            grad = X_fit.T @ score_d
            step = torch.einsum("gij,jg->ig", F_fit_inv, grad)
            ms = torch.max(torch.abs(step), dim=0, keepdim=True).values
            damp = torch.where(ms > 2.0, 2.0 / torch.clamp(ms, min=1e-12), torch.ones_like(ms))
            beta = beta + step * damp
            if float(torch.max(torch.abs(step * damp)).item()) < 1e-10:
                break
        eta = torch.clamp(log_Lt + X_fit @ beta, -25.0, 25.0)
        mu = torch.exp(eta)
        denom = torch.clamp(kt.unsqueeze(1) + phit * mu, min=1e-12)
        w = mu / denom
        F_full = torch.einsum("di,dj,dg->gij", Xt, Xt, w)
        tr_f = torch.clamp(1e-12 * torch.diagonal(F_full, dim1=1, dim2=2).sum(dim=1) / p, min=1e-15)
        F_full = F_full + tr_f[:, None, None] * eye_p
        _, logdet = torch.linalg.slogdet(F_full)
        F_inv = torch.linalg.inv(F_full)
        h_full = torch.clamp(w * torch.einsum("di,gij,dj->dg", Xt, F_inv, Xt), 0.0, 0.999)
        dv = _dev_t(Ct, mu, kt.unsqueeze(1), phit)
        Dstar = torch.sum(dv, dim=0) - logdet
        return beta, mu, w, h_full, F_inv, dv, Dstar

    with torch.no_grad():
        for s in range(0, G, blk):
            e = min(G, s + blk)
            Ct = torch.as_tensor(C[:, s:e], dtype=torch.float64, device=dev)
            phit = torch.as_tensor(phi[:, s:e], dtype=torch.float64, device=dev)
            bf, muf, wf, hf, finvf, dvf, dsf = _irls_t(Ct, phit, Xt, pinv_X, eye_p)
            _, _, _, _, _, _, ds0 = _irls_t(Ct, phit, X0t, pinv_X0, eye_p0)
            beta_o[:, s:e] = bf.cpu().numpy()
            mu_o[:, s:e] = muf.cpu().numpy()
            w_o[:, s:e] = wf.cpu().numpy()
            h_o[:, s:e] = hf.cpu().numpy()
            finv_o[s:e] = finvf.cpu().numpy()
            dev_o[:, s:e] = dvf.cpu().numpy()
            dd_o[s:e] = torch.clamp(ds0 - dsf, min=0.0).cpu().numpy()

    return {"beta": beta_o, "mu": mu_o, "w": w_o, "h": h_o, "Finv": finv_o, "dev": dev_o, "delta_D": dd_o}


def solve_paired_firth_qlf(Cn, Cp, Ln, Lp, kn, kp, phin, phip, X, X0, max_iter: int = 25, backend: str = "auto"):
    """Exact Block-Schur Paired 2-Pole Firth QLF (O(G * D * p^2) block-Schur paired solver).."""
    b = resolve_backend(backend)
    D, G = Cn.shape
    p = X.shape[1]
    p0 = X0.shape[1]
    Xs, X0s, R_mat = _orthonormalize_design(X, X0)

    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        Cnc = np.ascontiguousarray(Cn, dtype=np.float64)
        Cpc = np.ascontiguousarray(Cp, dtype=np.float64)
        Lnc = np.ascontiguousarray(Ln, dtype=np.float64)
        Lpc = np.ascontiguousarray(Lp, dtype=np.float64)
        knc = np.ascontiguousarray(kn, dtype=np.float64)
        kpc = np.ascontiguousarray(kp, dtype=np.float64)
        phinc = np.ascontiguousarray(phin, dtype=np.float64)
        phipc = np.ascontiguousarray(phip, dtype=np.float64)
        Xc = np.ascontiguousarray(Xs, dtype=np.float64)
        X0c = np.ascontiguousarray(X0s, dtype=np.float64)

        beta_o = np.empty((p, G), dtype=np.float64)
        mun_o = np.empty((D, G), dtype=np.float64)
        mup_o = np.empty((D, G), dtype=np.float64)
        wpair_o = np.empty((D, G), dtype=np.float64)
        hn_o = np.empty((D, G), dtype=np.float64)
        hp_o = np.empty((D, G), dtype=np.float64)
        sinv_o = np.empty((G, p, p), dtype=np.float64)
        devn_o = np.empty((D, G), dtype=np.float64)
        devp_o = np.empty((D, G), dtype=np.float64)
        dd_o = np.empty(G, dtype=np.float64)

        lib.solve_paired_firth_qlf_c(
            D, G, p, p0, max_iter,
            Cnc.ctypes.data_as(c_dbl_p), Cpc.ctypes.data_as(c_dbl_p),
            Lnc.ctypes.data_as(c_dbl_p), Lpc.ctypes.data_as(c_dbl_p),
            knc.ctypes.data_as(c_dbl_p), kpc.ctypes.data_as(c_dbl_p),
            phinc.ctypes.data_as(c_dbl_p), phipc.ctypes.data_as(c_dbl_p),
            Xc.ctypes.data_as(c_dbl_p), X0c.ctypes.data_as(c_dbl_p),
            beta_o.ctypes.data_as(c_dbl_p), mun_o.ctypes.data_as(c_dbl_p), mup_o.ctypes.data_as(c_dbl_p),
            wpair_o.ctypes.data_as(c_dbl_p), hn_o.ctypes.data_as(c_dbl_p), hp_o.ctypes.data_as(c_dbl_p),
            sinv_o.ctypes.data_as(c_dbl_p), devn_o.ctypes.data_as(c_dbl_p), devp_o.ctypes.data_as(c_dbl_p),
            dd_o.ctypes.data_as(c_dbl_p),
        )
        res = {
            "beta": beta_o, "mu_n": mun_o, "mu_p": mup_o, "w_pair": wpair_o,
            "h_n": hn_o, "h_p": hp_o, "Sinv": sinv_o, "dev_n": devn_o, "dev_p": devp_o, "delta_D": dd_o,
        }
    else:
        res = _solve_paired_firth_qlf_numpy(Cn, Cp, Ln, Lp, kn, kp, phin, phip, Xs, X0s, max_iter)

    R_inv = np.linalg.solve(R_mat, np.eye(p, dtype=np.float64))
    res["beta"] = R_inv @ res["beta"]
    res["Sinv"] = np.einsum("ij,gjk,lk->gil", R_inv, res["Sinv"], R_inv)
    return res


def _solve_paired_firth_qlf_numpy(Cn, Cp, Ln, Lp, kn, kp, phin, phip, X, X0, max_iter: int = 25):
    """Exact NumPy fallback for Block-Schur Paired 2-Pole Firth QLF."""
    D, G = Cn.shape
    p = X.shape[1]
    logLn = np.log(np.maximum(Ln, 1e-12))[:, None]
    logLp = np.log(np.maximum(Lp, 1e-12))[:, None]
    yn0 = np.log((Cn + 0.5 * kn[:, None]) / np.maximum(Ln, 1e-12)[:, None])
    yp0 = np.log((Cp + 0.5 * kp[:, None]) / np.maximum(Lp, 1e-12)[:, None])
    ydiff = yp0 - yn0

    def _run(Xf):
        pf = Xf.shape[1]
        alpha = yn0.copy()
        beta = np.linalg.lstsq(Xf, ydiff, rcond=None)[0]
        for _ in range(max_iter):
            xb = Xf @ beta
            mn = np.exp(np.clip(logLn + alpha, -25.0, 25.0))
            mp = np.exp(np.clip(logLp + alpha + xb, -25.0, 25.0))
            dn = np.maximum(kn[:, None] + phin * mn, 1e-12)
            dp = np.maximum(kp[:, None] + phip * mp, 1e-12)
            wn = mn / dn; wp = mp / dp
            Ad = np.maximum(wn + wp, 1e-15)
            wpr = (wn * wp) / Ad
            rn = wn / Ad; rp = wp / Ad
            S_full = np.einsum("di,dj,dg->gij", X, X, wpr)
            tr_f = np.maximum(1e-12 * np.trace(S_full, axis1=1, axis2=2) / p, 1e-15)
            S_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
            S_inv = np.linalg.inv(S_full)
            if pf == p:
                Sfit_inv = S_inv
            else:
                S_n = np.einsum("di,dj,dg->gij", Xf, Xf, wpr)
                tr_0 = np.maximum(1e-12 * np.trace(S_n, axis1=1, axis2=2) / pf, 1e-15)
                S_n[:, np.arange(pf), np.arange(pf)] += tr_0[:, None]
                Sfit_inv = np.linalg.inv(S_n)
            qf = np.einsum("di,gij,dj->dg", X, S_inv, X)
            hn = np.clip(rn + wpr * rp * qf, 0.0, 0.999)
            hp = np.clip(rp + wpr * rn * qf, 0.0, 0.999)
            sc_n = (Cn - mn) / dn + 0.5 * hn * (kn[:, None] / dn)
            sc_p = (Cp - mp) / dp + 0.5 * hp * (kp[:, None] / dp)
            grad_a = sc_n + sc_p
            grad_b = Xf.T @ (rn * sc_p - rp * sc_n)
            step_b = np.einsum("gij,jg->ig", Sfit_inv, grad_b)
            step_a = (grad_a - wp * (Xf @ step_b)) / Ad
            mtot = np.maximum(np.max(np.abs(step_b), axis=0, keepdims=True), np.max(np.abs(step_a), axis=0, keepdims=True))
            damp = np.where(mtot > 2.0, 2.0 / np.maximum(mtot, 1e-12), 1.0)
            beta = beta + step_b * damp
            alpha = alpha + step_a * damp
            if float(np.max(mtot * damp)) < 1e-10:
                break
        xb = Xf @ beta
        mn = np.exp(np.clip(logLn + alpha, -25.0, 25.0))
        mp = np.exp(np.clip(logLp + alpha + xb, -25.0, 25.0))
        dn = np.maximum(kn[:, None] + phin * mn, 1e-12)
        dp = np.maximum(kp[:, None] + phip * mp, 1e-12)
        wn = mn / dn; wp = mp / dp
        Ad = np.maximum(wn + wp, 1e-15)
        wpr = (wn * wp) / Ad
        rn = wn / Ad; rp = wp / Ad
        S_full = np.einsum("di,dj,dg->gij", X, X, wpr)
        tr_f = np.maximum(1e-12 * np.trace(S_full, axis1=1, axis2=2) / p, 1e-15)
        S_full[:, np.arange(p), np.arange(p)] += tr_f[:, None]
        _, ld_S = np.linalg.slogdet(S_full)
        S_inv = np.linalg.inv(S_full)
        qf = np.einsum("di,gij,dj->dg", X, S_inv, X)
        hn = np.clip(rn + wpr * rp * qf, 0.0, 0.999)
        hp = np.clip(rp + wpr * rn * qf, 0.0, 0.999)
        dvn = _nb_quasi_deviance_np(Cn, mn, kn[:, None], phin)
        dvp = _nb_quasi_deviance_np(Cp, mp, kp[:, None], phip)
        Dstar = np.sum(dvn + dvp, axis=0) - (np.sum(np.log(Ad), axis=0) + ld_S)
        return beta, mn, mp, wpr, hn, hp, S_inv, dvn, dvp, Dstar

    bf, mn, mp, wpr, hn, hp, sinv, dvn, dvp, ds_f = _run(X)
    _, _, _, _, _, _, _, _, _, ds_0 = _run(X0)
    return {
        "beta": bf, "mu_n": mn, "mu_p": mp, "w_pair": wpr,
        "h_n": hn, "h_p": hp, "Sinv": sinv, "dev_n": dvn, "dev_p": dvp,
        "delta_D": np.maximum(0.0, ds_0 - ds_f),
    }


def expected_deviance_moments(mu, k, phi, backend: str = "auto"):
    b = resolve_backend(backend)
    D, G = mu.shape
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        muc = np.ascontiguousarray(mu, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        e_o = np.empty((D, G), dtype=np.float64)
        v_o = np.empty((D, G), dtype=np.float64)
        lib.expected_deviance_moments_c(
            D, G, muc.ctypes.data_as(c_dbl_p), kc.ctypes.data_as(c_dbl_p), phic.ctypes.data_as(c_dbl_p),
            e_o.ctypes.data_as(c_dbl_p), v_o.ctypes.data_as(c_dbl_p),
        )
        return e_o, v_o

    # NumPy fallback for expected NB deviance moments.
    mu_e = np.maximum(mu / np.maximum(k[:, None], 1e-12), 1e-12)
    phi_e = np.maximum(phi * np.maximum(k[:, None], 1e-12), 1e-8)
    r_all = 1.0 / np.maximum(phi_e, 1e-6)
    e_d = np.empty_like(mu_e)
    v_d = np.empty_like(mu_e)

    big = mu_e >= 25.0
    if np.any(big):
        rb = r_all[big]
        mb = mu_e[big]
        e_gam = np.where(rb > 1e4, 1.0 + 1.0 / (3.0 * rb), 2.0 * rb * (np.log(rb) - special.digamma(rb)))
        v_gam = np.where(rb > 1e4, 2.0 + 2.0 / rb, 4.0 * (rb ** 2) * (special.polygamma(1, rb) - 1.0 / rb))
        e_d[big] = np.clip(e_gam + 1.0 / (6.0 * mb), 0.05, 5.0)
        v_d[big] = np.clip(v_gam + 2.0 / (3.0 * mb), 0.05, 25.0)

    small = ~big
    if np.any(small):
        ms = mu_e[small]
        ps = phi_e[small]
        rs = r_all[small]
        sd = np.sqrt(ms + ps * ms * ms)
        K_hi = int(np.clip(np.ceil(np.max(ms + 10.0 * sd)) + 8, 30, 600))
        ks = np.arange(K_hi, dtype=np.float64)[None, :]
        r_col = rs[:, None]
        m_col = ms[:, None]
        p_nb = r_col / (r_col + m_col)
        log_pmf = (
            special.gammaln(ks + r_col) - special.gammaln(r_col) - special.gammaln(ks + 1.0)
            + r_col * np.log(np.maximum(p_nb, 1e-300))
            + ks * np.log(np.maximum(1.0 - p_nb, 1e-300))
        )
        pmf = np.exp(np.clip(log_pmf, -700.0, 0.0))
        t1 = np.where(ks > 0, ks * np.log(np.maximum(ks, 1e-300) / m_col), 0.0)
        t2 = (ks + r_col) * np.log((ks + r_col) / (m_col + r_col))
        dev_k = np.maximum(0.0, 2.0 * (t1 - t2))
        mass = np.sum(pmf, axis=1)
        e_s = np.sum(pmf * dev_k, axis=1)
        e2_s = np.sum(pmf * (dev_k ** 2), axis=1)
        renorm = (mass > 0.5) & (mass < 0.9999)
        e_s = np.where(renorm, e_s / np.maximum(mass, 1e-12), e_s)
        e2_s = np.where(renorm, e2_s / np.maximum(mass, 1e-12), e2_s)
        e_d[small] = np.clip(e_s, 0.05, 5.0)
        v_d[small] = np.clip(np.maximum(e2_s - e_s ** 2, 1e-6), 0.05, 25.0)
    return e_d, v_d


def pairwise_shifts(C, L, k, phi, pairs: np.ndarray, backend: str = "auto"):
    b = resolve_backend(backend)
    D, G = C.shape
    P = len(pairs)
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        Cc = np.ascontiguousarray(C, dtype=np.float64)
        Lc = np.ascontiguousarray(L, dtype=np.float64)
        kc = np.ascontiguousarray(k, dtype=np.float64)
        phic = np.ascontiguousarray(phi, dtype=np.float64)
        pc = np.ascontiguousarray(pairs, dtype=np.int32)
        d_o = np.empty(P, dtype=np.float64)
        i_o = np.empty(P, dtype=np.float64)
        lib.pairwise_shifts_c(
            D, G, P, Cc.ctypes.data_as(c_dbl_p), Lc.ctypes.data_as(c_dbl_p),
            kc.ctypes.data_as(c_dbl_p), phic.ctypes.data_as(c_dbl_p), pc.ctypes.data_as(c_i32_p),
            d_o.ctypes.data_as(c_dbl_p), i_o.ctypes.data_as(c_dbl_p),
        )
        return d_o, i_o

    # Exact NumPy fallback matching C++20 unbounded signed NB deviance EM+Newton
    slab_vars = np.array([1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0], dtype=np.float64)
    d_o = np.zeros(P, dtype=np.float64)
    i_o = np.zeros(P, dtype=np.float64)
    for pi_idx in range(P):
        d1, d2 = int(pairs[pi_idx, 0]), int(pairs[pi_idx, 1])
        L1, L2 = float(L[d1]), float(L[d2])
        if L1 <= 0 or L2 <= 0:
            continue
        y1, y2 = C[d1], C[d2]
        S = y1 + y2
        act = S > 0
        if np.sum(act) < 5:
            continue
        y1a, y2a, Sa = y1[act], y2[act], S[act]
        ph1 = np.maximum(phi[d1, act], 1e-6)
        ph2 = np.maximum(phi[d2, act], 1e-6)
        both = (y1a > 0) & (y2a > 0)
        delta = 0.0
        if np.sum(both) >= 10:
            x = np.sort(np.log((y1a[both] / L1) / (y2a[both] / L2)))
            n = len(x)
            while n > 3:
                h = (n + 1) // 2
                j = int(np.argmin(x[h - 1:] - x[:n - h + 1]))
                x = x[j:j + h]
                n = len(x)
            delta = float(x[0]) if n == 1 else (0.5 * float(x[0] + x[1]) if n == 2 else (
                0.5 * float(x[0] + x[1]) if (x[1] - x[0]) < (x[2] - x[1]) else (
                    0.5 * float(x[1] + x[2]) if (x[2] - x[1]) < (x[1] - x[0]) else float(x[1])
                )
            ))
        pi0 = 0.65
        pi_pos = np.full(8, 0.35 / 16.0)
        pi_neg = np.full(8, 0.35 / 16.0)
        log_Lr = np.log(L1 / L2)
        curv = 1.0
        for _ in range(40):
            p_v = float(special.expit(np.clip(log_Lr + delta, -20.0, 20.0)))
            q_v = 1.0 - p_v
            mu1 = np.maximum(p_v * Sa, 1e-12)
            mu2 = np.maximum(q_v * Sa, 1e-12)
            dev_pair = _nb_quasi_deviance_np(y1a, mu1, k[d1], ph1) + _nb_quasi_deviance_np(y2a, mu2, k[d2], ph2)
            resid = q_v * y1a - p_v * y2a
            z = np.where(resid >= 0.0, 1.0, -1.0) * np.sqrt(np.maximum(dev_pair, 0.0))
            f0 = np.exp(-0.5 * np.minimum(z * z, 700.0)) / np.sqrt(2.0 * np.pi)
            vt = 1.0 + slab_vars[None, :]
            sdt = np.sqrt(vt)
            sphi = np.sqrt(slab_vars[None, :] / vt)
            base = 2.0 * np.exp(-0.5 * np.minimum((z[:, None] ** 2) / vt, 700.0)) / (np.sqrt(2.0 * np.pi) * sdt)
            num0 = pi0 * f0
            npv = base * special.ndtr(z[:, None] * sphi) * pi_pos[None, :]
            nnv = base * special.ndtr(-z[:, None] * sphi) * pi_neg[None, :]
            denom = np.maximum(num0 + npv.sum(axis=1) + nnv.sum(axis=1), 1e-300)
            r0 = num0 / denom
            pi0 = float(np.clip(r0.mean(), 0.05, 0.999))
            pi_pos = np.maximum((npv / denom[:, None]).mean(axis=0), 1e-5)
            pi_neg = np.maximum((nnv / denom[:, None]).mean(axis=0), 1e-5)
            tot_p = pi0 + pi_pos.sum() + pi_neg.sum()
            pi0 /= tot_p; pi_pos /= tot_p; pi_neg /= tot_p
            w1 = mu1 / np.maximum(k[d1] + ph1 * mu1, 1e-12)
            w2 = mu2 / np.maximum(k[d2] + ph2 * mu2, 1e-12)
            w_pair = (w1 * w2) / np.maximum(w1 + w2, 1e-15)
            sc_delta = w_pair * (y1a / mu1 - y2a / mu2)
            curv = float(np.sum(r0 * w_pair))
            grad = float(np.sum(r0 * sc_delta))
            if curv <= 1e-12:
                break
            step = float(np.clip(grad / curv, -1.0, 1.0))
            delta += step
            if abs(step) < 1e-10:
                break
        d_o[pi_idx] = delta
        i_o[pi_idx] = max(curv, 0.0)
    return d_o, i_o


def accumulate_csr_strata(Y_csr, donor_idx: np.ndarray, stratum_idx: np.ndarray, ell: np.ndarray, K: int, D: int, backend: str = "auto"):
    b = resolve_backend(backend)
    N, G = Y_csr.shape
    if b == "cpp" or (b == "cuda" and _load_cpp_lib() is not None):
        lib = _load_cpp_lib()
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        data = np.ascontiguousarray(Y_csr.data, dtype=np.float64)
        indices = np.ascontiguousarray(Y_csr.indices, dtype=np.int32)
        indptr = np.ascontiguousarray(Y_csr.indptr, dtype=np.int64)
        d_arr = np.ascontiguousarray(donor_idx, dtype=np.int32)
        s_arr = np.ascontiguousarray(stratum_idx, dtype=np.int32)
        e_arr = np.ascontiguousarray(ell, dtype=np.float64)

        C_o = np.empty((K, D, G), dtype=np.float64)
        Q_o = np.empty((K, D, G), dtype=np.float64)
        CYe_o = np.empty((K, D, G), dtype=np.float64)
        L_o = np.empty((K, D), dtype=np.float64)
        S2_o = np.empty((K, D), dtype=np.float64)
        T3_o = np.empty((K, D), dtype=np.float64)
        cnt_o = np.empty((K, D), dtype=np.int64)

        lib.accumulate_csr_strata_c(
            N, K, D, G,
            data.ctypes.data_as(c_dbl_p), indices.ctypes.data_as(c_i32_p), indptr.ctypes.data_as(c_i64_p),
            d_arr.ctypes.data_as(c_i32_p), s_arr.ctypes.data_as(c_i32_p), e_arr.ctypes.data_as(c_dbl_p),
            C_o.ctypes.data_as(c_dbl_p), Q_o.ctypes.data_as(c_dbl_p), CYe_o.ctypes.data_as(c_dbl_p),
            L_o.ctypes.data_as(c_dbl_p), S2_o.ctypes.data_as(c_dbl_p), T3_o.ctypes.data_as(c_dbl_p),
            cnt_o.ctypes.data_as(c_i64_p),
        )
        return {"C": C_o, "Q": Q_o, "CYe": CYe_o, "L": L_o, "S2": S2_o, "T3": T3_o, "count": cnt_o}

    import scipy.sparse as sp
    bucket = stratum_idx * D + donor_idx
    KD = K * D
    M_ind = sp.csr_matrix((np.ones(N, dtype=np.float64), (bucket, np.arange(N))), shape=(KD, N))
    C_o = (M_ind @ Y_csr).toarray().reshape(K, D, G)
    Y_sq = Y_csr.copy(); Y_sq.data = Y_sq.data ** 2
    Q_o = (M_ind @ Y_sq).toarray().reshape(K, D, G)
    M_ell = sp.csr_matrix((ell, (bucket, np.arange(N))), shape=(KD, N))
    CYe_o = (M_ell @ Y_csr).toarray().reshape(K, D, G)
    L_o = np.bincount(bucket, weights=ell, minlength=KD).reshape(K, D)
    S2_o = np.bincount(bucket, weights=ell ** 2, minlength=KD).reshape(K, D)
    T3_o = np.bincount(bucket, weights=ell ** 3, minlength=KD).reshape(K, D)
    cnt_o = np.bincount(bucket, minlength=KD).astype(np.int64).reshape(K, D)
    return {"C": C_o, "Q": Q_o, "CYe": CYe_o, "L": L_o, "S2": S2_o, "T3": T3_o, "count": cnt_o}
