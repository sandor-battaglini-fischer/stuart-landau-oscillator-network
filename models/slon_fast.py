"""PyTorch autograd wrapper around models/libslon_fast.so for fast CPU SLON integration."""
import ctypes
import os
import torch

_LIB = None
_LIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libslon_fast.so")


def _load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not os.path.isfile(_LIB_PATH):
        return None
    lib = ctypes.CDLL(_LIB_PATH)
    c_i64 = ctypes.c_int64
    c_int = ctypes.c_int
    c_vp = ctypes.c_void_p

    for suffix, c_fp in (("f32", ctypes.c_float), ("f64", ctypes.c_double)):
        getattr(lib, f"slon_forward_{suffix}").argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i64, c_i64, c_i64, c_fp, c_fp, c_fp, c_int, c_int, c_int, c_i64, c_int,
        ]
        getattr(lib, f"slon_forward_{suffix}").restype = None
        getattr(lib, f"slon_backward_{suffix}").argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            c_i64, c_i64, c_i64, c_fp, c_fp, c_fp, c_int, c_int, c_int, c_i64,
        ]
        getattr(lib, f"slon_backward_{suffix}").restype = None

    _LIB = lib
    return _LIB


def is_available():
    return _load_lib() is not None


class SLONFastCPUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, i2h_all, zr0, zi0, w_h2h, b_h2h, lam, om, gr, gi,
                gain_rec, alpha, h, use_tanh, linear_dynamics, is_rk4, substeps):
        lib = _load_lib()
        i2h_c = i2h_all.contiguous()
        zr = zr0.contiguous().clone()
        zi = zi0.contiguous().clone()
        w_t = w_h2h.t().contiguous()
        b_c = b_h2h.contiguous()
        lam_c, om_c, gr_c, gi_c = lam.contiguous(), om.contiguous(), gr.contiguous(), gi.contiguous()

        T_len, B, N = i2h_c.shape
        stages_per_sub = 4 if is_rk4 else 1
        S = T_len * substeps * stages_per_sub
        save = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4])

        saved_zcat = torch.empty((S, B, 2 * N), dtype=i2h_c.dtype) if save else torch.empty(0, dtype=i2h_c.dtype)
        saved_tanh = torch.empty((S, B, N), dtype=i2h_c.dtype) if (save and use_tanh) else torch.empty(0, dtype=i2h_c.dtype)

        fn = lib.slon_forward_f64 if i2h_c.dtype == torch.float64 else lib.slon_forward_f32
        fn(
            i2h_c.data_ptr(), zr.data_ptr(), zi.data_ptr(), w_t.data_ptr(), b_c.data_ptr(),
            lam_c.data_ptr(), om_c.data_ptr(), gr_c.data_ptr(), gi_c.data_ptr(),
            saved_zcat.data_ptr() if save else 0,
            saved_tanh.data_ptr() if (save and use_tanh) else 0,
            T_len, B, N, float(gain_rec), float(alpha), float(h),
            int(use_tanh), int(linear_dynamics), int(is_rk4), int(substeps), int(save),
        )

        if save:
            ctx.save_for_backward(saved_zcat, saved_tanh, w_h2h, lam_c, om_c, gr_c, gi_c)
            ctx.meta = (float(gain_rec), float(alpha), float(h), bool(use_tanh),
                        bool(linear_dynamics), bool(is_rk4), T_len, int(substeps))
        return zr, zi

    @staticmethod
    def backward(ctx, grad_zr, grad_zi):
        lib = _load_lib()
        saved_zcat, saved_tanh, w_h2h, lam_c, om_c, gr_c, gi_c = ctx.saved_tensors
        gain_rec, alpha, h, use_tanh, linear_dynamics, is_rk4, T_len, substeps = ctx.meta

        dzr = grad_zr.contiguous().clone()
        dzi = grad_zi.contiguous().clone()
        w_c = w_h2h.contiguous()
        B, N = dzr.shape
        stages_per_sub = 4 if is_rk4 else 1
        S = T_len * substeps * stages_per_sub

        grad_i2h = torch.zeros((T_len, B, N), dtype=dzr.dtype)
        dpre_all = torch.empty((S, B, N), dtype=dzr.dtype)

        fn = lib.slon_backward_f64 if dzr.dtype == torch.float64 else lib.slon_backward_f32
        fn(
            dzr.data_ptr(), dzi.data_ptr(),
            saved_zcat.data_ptr(), saved_tanh.data_ptr() if use_tanh else 0,
            w_c.data_ptr(), lam_c.data_ptr(), om_c.data_ptr(), gr_c.data_ptr(), gi_c.data_ptr(),
            grad_i2h.data_ptr(), dpre_all.data_ptr(),
            T_len, B, N, gain_rec, alpha, h,
            int(use_tanh), int(linear_dynamics), int(is_rk4), substeps,
        )

        dpre_flat = dpre_all.reshape(S * B, N)
        zcat_flat = saved_zcat.reshape(S * B, 2 * N)
        grad_w = torch.mm(dpre_flat.t(), zcat_flat) * gain_rec
        grad_b = dpre_flat.sum(dim=0) * gain_rec

        return grad_i2h, dzr, dzi, grad_w, grad_b, None, None, None, None, None, None, None, None, None, None, None
