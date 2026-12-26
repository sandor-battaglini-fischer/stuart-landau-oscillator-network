#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

// Cache-friendly C = A (B x K) @ Bmat (K x M) for small B, K, M (e.g. 64 x 100 x 50).
// Stores A row-major (B x K), Bmat row-major (K x M), C row-major (B x M).
template <typename T>
inline void gemm_nn(
    const T* __restrict__ A,
    const T* __restrict__ Bmat,
    T* __restrict__ C,
    int64_t B,
    int64_t K,
    int64_t M) {
  std::memset(C, 0, sizeof(T) * static_cast<size_t>(B * M));
  for (int64_t b = 0; b < B; ++b) {
    T* __restrict__ c_row = C + b * M;
    const T* __restrict__ a_row = A + b * K;
    for (int64_t k = 0; k < K; ++k) {
      const T a_bk = a_row[k];
      const T* __restrict__ b_row = Bmat + k * M;
      for (int64_t m = 0; m < M; ++m) {
        c_row[m] += a_bk * b_row[m];
      }
    }
  }
}

template <typename T>
inline void pack_zcat(const T* __restrict__ zr, const T* __restrict__ zi, T* __restrict__ zcat, int64_t B, int64_t N) {
  const int64_t twoN = 2 * N;
  for (int64_t b = 0; b < B; ++b) {
    std::memcpy(zcat + b * twoN, zr + b * N, sizeof(T) * static_cast<size_t>(N));
    std::memcpy(zcat + b * twoN + N, zi + b * N, sizeof(T) * static_cast<size_t>(N));
  }
}

template <typename T>
inline void rhs_stage_fwd(
    const T* __restrict__ xr,
    const T* __restrict__ xi,
    const T* __restrict__ u,
    const T* __restrict__ w_t,  // (2N, N)
    const T* __restrict__ b_h2h,
    const T* __restrict__ lam,
    const T* __restrict__ om,
    const T* __restrict__ gr,
    const T* __restrict__ gi,
    T* __restrict__ zcat_dst,   // (B, 2N)
    T* __restrict__ pre_buf,    // (B, N)
    T* __restrict__ kr,
    T* __restrict__ ki,
    T* __restrict__ tanh_dst,   // (B, N) or nullptr
    int64_t B,
    int64_t N,
    T gain_rec,
    T alpha,
    bool use_tanh,
    bool linear_dynamics) {
  pack_zcat<T>(xr, xi, zcat_dst, B, N);
  gemm_nn<T>(zcat_dst, w_t, pre_buf, B, 2 * N, N);
  for (int64_t b = 0; b < B; ++b) {
    const int64_t row = b * N;
    for (int64_t n = 0; n < N; ++n) {
      const int64_t idx = row + n;
      const T pre = u[idx] + gain_rec * (pre_buf[idx] + b_h2h[n]);
      T f;
      if (use_tanh) {
        const T th = std::tanh(pre);
        if (tanh_dst) tanh_dst[idx] = th;
        f = alpha * th;
      } else {
        f = alpha * pre;
      }
      const T x = xr[idx];
      const T y = xi[idx];
      T dr = lam[n] * x - om[n] * y + f;
      T di = lam[n] * y + om[n] * x;
      if (!linear_dynamics) {
        const T r2 = x * x + y * y;
        dr += (gr[n] * x - gi[n] * y) * r2;
        di += (gr[n] * y + gi[n] * x) * r2;
      }
      kr[idx] = dr;
      ki[idx] = di;
    }
  }
}

template <typename T>
inline void rhs_stage_bwd(
    const T* __restrict__ zcat,      // (B, 2N)
    const T* __restrict__ tanh_val,  // (B, N) or nullptr
    const T* __restrict__ gkr,
    const T* __restrict__ gki,
    const T* __restrict__ w_h2h,     // (N, 2N)
    const T* __restrict__ lam,
    const T* __restrict__ om,
    const T* __restrict__ gr,
    const T* __restrict__ gi,
    T* __restrict__ dpre_dst,        // (B, N)
    T* __restrict__ grad_u_t,        // (B, N) accumulated
    T* __restrict__ drec_buf,        // (B, 2N)
    T* __restrict__ out_dx,          // (B, N)
    T* __restrict__ out_dy,          // (B, N)
    int64_t B,
    int64_t N,
    T gain_rec,
    T alpha,
    bool use_tanh,
    bool linear_dynamics) {
  const int64_t twoN = 2 * N;
  for (int64_t b = 0; b < B; ++b) {
    const int64_t row = b * N;
    const T* __restrict__ zc_row = zcat + b * twoN;
    for (int64_t n = 0; n < N; ++n) {
      const int64_t idx = row + n;
      const T x = zc_row[n];
      const T y = zc_row[N + n];
      const T kr = gkr[idx];
      const T ki = gki[idx];
      T dp;
      if (use_tanh) {
        const T th = tanh_val[idx];
        dp = kr * alpha * (T(1) - th * th);
      } else {
        dp = kr * alpha;
      }
      dpre_dst[idx] = dp;
      grad_u_t[idx] += dp;

      T dx = lam[n] * kr + om[n] * ki;
      T dy = -om[n] * kr + lam[n] * ki;
      if (!linear_dynamics) {
        const T r2 = x * x + y * y;
        const T a = gr[n] * x - gi[n] * y;
        const T c = gr[n] * y + gi[n] * x;
        const T s = T(2) * (a * kr + c * ki);
        dx += r2 * (gr[n] * kr + gi[n] * ki) + s * x;
        dy += r2 * (-gi[n] * kr + gr[n] * ki) + s * y;
      }
      out_dx[idx] = dx;
      out_dy[idx] = dy;
    }
  }
  gemm_nn<T>(dpre_dst, w_h2h, drec_buf, B, N, twoN);
  for (int64_t b = 0; b < B; ++b) {
    const int64_t row = b * N;
    const T* __restrict__ rrow = drec_buf + b * twoN;
    for (int64_t n = 0; n < N; ++n) {
      out_dx[row + n] += gain_rec * rrow[n];
      out_dy[row + n] += gain_rec * rrow[N + n];
    }
  }
}

template <typename T>
void forward_impl(
    const T* i2h_all,
    T* zr,
    T* zi,
    const T* w_t,
    const T* b_h2h,
    const T* lam,
    const T* om,
    const T* gr,
    const T* gi,
    T* saved_zcat,
    T* saved_tanh,
    int64_t T_len,
    int64_t B,
    int64_t N,
    T gain_rec,
    T alpha,
    T h,
    bool use_tanh,
    bool linear_dynamics,
    bool is_rk4,
    int64_t substeps,
    bool save_for_bwd) {
  const int64_t BN = B * N;
  const int64_t B2N = B * 2 * N;
  const T half_h = T(0.5) * h;
  const T sixth_h = h / T(6.0);

  std::vector<T> zcat_tmp(save_for_bwd ? 0 : static_cast<size_t>(B2N));
  std::vector<T> pre_buf(static_cast<size_t>(BN));
  std::vector<T> k1r(static_cast<size_t>(BN)), k1i(static_cast<size_t>(BN));
  std::vector<T> k2r(is_rk4 ? static_cast<size_t>(BN) : 0), k2i(is_rk4 ? static_cast<size_t>(BN) : 0);
  std::vector<T> k3r(is_rk4 ? static_cast<size_t>(BN) : 0), k3i(is_rk4 ? static_cast<size_t>(BN) : 0);
  std::vector<T> k4r(is_rk4 ? static_cast<size_t>(BN) : 0), k4i(is_rk4 ? static_cast<size_t>(BN) : 0);
  std::vector<T> ztr(is_rk4 ? static_cast<size_t>(BN) : 0), zti(is_rk4 ? static_cast<size_t>(BN) : 0);

  auto eval = [&](const T* xr, const T* xi, const T* u, T* kr, T* ki, int64_t sidx) {
    T* zc = save_for_bwd ? (saved_zcat + sidx * B2N) : zcat_tmp.data();
    T* th = (save_for_bwd && use_tanh) ? (saved_tanh + sidx * BN) : nullptr;
    rhs_stage_fwd<T>(xr, xi, u, w_t, b_h2h, lam, om, gr, gi, zc, pre_buf.data(), kr, ki, th,
                     B, N, gain_rec, alpha, use_tanh, linear_dynamics);
  };

  int64_t sidx = 0;
  for (int64_t t = 0; t < T_len; ++t) {
    const T* u = i2h_all + t * BN;
    for (int64_t k = 0; k < substeps; ++k) {
      if (!is_rk4) {
        eval(zr, zi, u, k1r.data(), k1i.data(), sidx++);
        for (int64_t i = 0; i < BN; ++i) {
          zr[i] += h * k1r[i];
          zi[i] += h * k1i[i];
        }
      } else {
        eval(zr, zi, u, k1r.data(), k1i.data(), sidx++);
        for (int64_t i = 0; i < BN; ++i) {
          ztr[i] = zr[i] + half_h * k1r[i];
          zti[i] = zi[i] + half_h * k1i[i];
        }
        eval(ztr.data(), zti.data(), u, k2r.data(), k2i.data(), sidx++);
        for (int64_t i = 0; i < BN; ++i) {
          ztr[i] = zr[i] + half_h * k2r[i];
          zti[i] = zi[i] + half_h * k2i[i];
        }
        eval(ztr.data(), zti.data(), u, k3r.data(), k3i.data(), sidx++);
        for (int64_t i = 0; i < BN; ++i) {
          ztr[i] = zr[i] + h * k3r[i];
          zti[i] = zi[i] + h * k3i[i];
        }
        eval(ztr.data(), zti.data(), u, k4r.data(), k4i.data(), sidx++);
        for (int64_t i = 0; i < BN; ++i) {
          zr[i] += sixth_h * (k1r[i] + T(2) * k2r[i] + T(2) * k3r[i] + k4r[i]);
          zi[i] += sixth_h * (k1i[i] + T(2) * k2i[i] + T(2) * k3i[i] + k4i[i]);
        }
      }
    }
  }
}

template <typename T>
void backward_impl(
    T* dzr,
    T* dzi,
    const T* saved_zcat,
    const T* saved_tanh,
    const T* w_h2h,
    const T* lam,
    const T* om,
    const T* gr,
    const T* gi,
    T* grad_i2h,
    T* dpre_all,
    int64_t T_len,
    int64_t B,
    int64_t N,
    T gain_rec,
    T alpha,
    T h,
    bool use_tanh,
    bool linear_dynamics,
    bool is_rk4,
    int64_t substeps) {
  const int64_t BN = B * N;
  const int64_t B2N = B * 2 * N;
  const int64_t stages_per_sub = is_rk4 ? 4 : 1;
  const int64_t S = T_len * substeps * stages_per_sub;
  const T half_h = T(0.5) * h;
  const T third_h = h / T(3.0);
  const T sixth_h = h / T(6.0);

  std::vector<T> drec_buf(static_cast<size_t>(B2N));
  std::vector<T> dkr(static_cast<size_t>(BN)), dki(static_cast<size_t>(BN));
  std::vector<T> dzsr(static_cast<size_t>(BN)), dzsi(static_cast<size_t>(BN));
  std::vector<T> dznr(is_rk4 ? static_cast<size_t>(BN) : 0), dzni(is_rk4 ? static_cast<size_t>(BN) : 0);

  auto bwd = [&](int64_t sidx, int64_t t) {
    const T* zc = saved_zcat + sidx * B2N;
    const T* th = use_tanh ? (saved_tanh + sidx * BN) : nullptr;
    T* dpre = dpre_all + sidx * BN;
    T* gu_t = grad_i2h + t * BN;
    rhs_stage_bwd<T>(zc, th, dkr.data(), dki.data(), w_h2h, lam, om, gr, gi,
                     dpre, gu_t, drec_buf.data(), dzsr.data(), dzsi.data(),
                     B, N, gain_rec, alpha, use_tanh, linear_dynamics);
  };

  int64_t sidx = S - 1;
  for (int64_t t = T_len - 1; t >= 0; --t) {
    for (int64_t k = substeps - 1; k >= 0; --k) {
      if (!is_rk4) {
        for (int64_t i = 0; i < BN; ++i) {
          dkr[i] = h * dzr[i];
          dki[i] = h * dzi[i];
        }
        bwd(sidx--, t);
        for (int64_t i = 0; i < BN; ++i) {
          dzr[i] += dzsr[i];
          dzi[i] += dzsi[i];
        }
      } else {
        std::memcpy(dznr.data(), dzr, sizeof(T) * static_cast<size_t>(BN));
        std::memcpy(dzni.data(), dzi, sizeof(T) * static_cast<size_t>(BN));

        for (int64_t i = 0; i < BN; ++i) {
          dkr[i] = sixth_h * dznr[i];
          dki[i] = sixth_h * dzni[i];
        }
        bwd(sidx--, t);
        for (int64_t i = 0; i < BN; ++i) {
          dzr[i] += dzsr[i];
          dzi[i] += dzsi[i];
          dkr[i] = third_h * dznr[i] + h * dzsr[i];
          dki[i] = third_h * dzni[i] + h * dzsi[i];
        }
        bwd(sidx--, t);
        for (int64_t i = 0; i < BN; ++i) {
          dzr[i] += dzsr[i];
          dzi[i] += dzsi[i];
          dkr[i] = third_h * dznr[i] + half_h * dzsr[i];
          dki[i] = third_h * dzni[i] + half_h * dzsi[i];
        }
        bwd(sidx--, t);
        for (int64_t i = 0; i < BN; ++i) {
          dzr[i] += dzsr[i];
          dzi[i] += dzsi[i];
          dkr[i] = sixth_h * dznr[i] + half_h * dzsr[i];
          dki[i] = sixth_h * dzni[i] + half_h * dzsi[i];
        }
        bwd(sidx--, t);
        for (int64_t i = 0; i < BN; ++i) {
          dzr[i] += dzsr[i];
          dzi[i] += dzsi[i];
        }
      }
    }
  }
}

}  // namespace

extern "C" {

void slon_forward_f32(
    const float* i2h_all, float* zr, float* zi, const float* w_t, const float* b_h2h,
    const float* lam, const float* om, const float* gr, const float* gi,
    float* saved_zcat, float* saved_tanh,
    int64_t T_len, int64_t B, int64_t N,
    float gain_rec, float alpha, float h,
    int use_tanh, int linear_dynamics, int is_rk4, int64_t substeps, int save_for_bwd) {
  forward_impl<float>(i2h_all, zr, zi, w_t, b_h2h, lam, om, gr, gi, saved_zcat, saved_tanh,
                      T_len, B, N, gain_rec, alpha, h, use_tanh != 0, linear_dynamics != 0,
                      is_rk4 != 0, substeps, save_for_bwd != 0);
}

void slon_backward_f32(
    float* dzr, float* dzi, const float* saved_zcat, const float* saved_tanh,
    const float* w_h2h, const float* lam, const float* om, const float* gr, const float* gi,
    float* grad_i2h, float* dpre_all,
    int64_t T_len, int64_t B, int64_t N,
    float gain_rec, float alpha, float h,
    int use_tanh, int linear_dynamics, int is_rk4, int64_t substeps) {
  backward_impl<float>(dzr, dzi, saved_zcat, saved_tanh, w_h2h, lam, om, gr, gi,
                       grad_i2h, dpre_all, T_len, B, N, gain_rec, alpha, h,
                       use_tanh != 0, linear_dynamics != 0, is_rk4 != 0, substeps);
}

void slon_forward_f64(
    const double* i2h_all, double* zr, double* zi, const double* w_t, const double* b_h2h,
    const double* lam, const double* om, const double* gr, const double* gi,
    double* saved_zcat, double* saved_tanh,
    int64_t T_len, int64_t B, int64_t N,
    double gain_rec, double alpha, double h,
    int use_tanh, int linear_dynamics, int is_rk4, int64_t substeps, int save_for_bwd) {
  forward_impl<double>(i2h_all, zr, zi, w_t, b_h2h, lam, om, gr, gi, saved_zcat, saved_tanh,
                       T_len, B, N, gain_rec, alpha, h, use_tanh != 0, linear_dynamics != 0,
                       is_rk4 != 0, substeps, save_for_bwd != 0);
}

void slon_backward_f64(
    double* dzr, double* dzi, const double* saved_zcat, const double* saved_tanh,
    const double* w_h2h, const double* lam, const double* om, const double* gr, const double* gi,
    double* grad_i2h, double* dpre_all,
    int64_t T_len, int64_t B, int64_t N,
    double gain_rec, double alpha, double h,
    int use_tanh, int linear_dynamics, int is_rk4, int64_t substeps) {
  backward_impl<double>(dzr, dzi, saved_zcat, saved_tanh, w_h2h, lam, om, gr, gi,
                        grad_i2h, dpre_all, T_len, B, N, gain_rec, alpha, h,
                        use_tanh != 0, linear_dynamics != 0, is_rk4 != 0, substeps);
}

}  // extern "C"
