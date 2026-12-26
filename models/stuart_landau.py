import math
import torch

from models import slon_fast

class SLON(torch.nn.Module):

    def __init__(
        self,
        num_input,
        num_nodes,
        num_output,
        h,
        alpha,
        omega,
        gamma,
        lambda_param=None,
        gamma_real=None,
        gamma_imag=None,
        use_tanh=True,
        linear_dynamics=False,
        integrator="euler",
        substeps=1,
    ):
        super().__init__()

        if integrator not in ("euler", "rk4"):
            raise ValueError(f"integrator must be 'euler' or 'rk4', got {integrator!r}")
        if int(substeps) < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps!r}")

        self.num_input = num_input
        self.num_nodes = num_nodes
        self.num_output = num_output

        self.h = h
        self.alpha = alpha
        self.use_tanh = use_tanh
        self.linear_dynamics = linear_dynamics
        self.integrator = integrator
        self.substeps = int(substeps)

        if lambda_param is None:
            lambda_tensor = torch.ones(num_nodes) * (-abs(gamma))
        else:
            lambda_tensor = (
                lambda_param
                if isinstance(lambda_param, torch.Tensor)
                else torch.ones(num_nodes) * lambda_param
            )

        if isinstance(omega, torch.Tensor):
            omega_tensor = omega
        else:
            omega_tensor = torch.ones(num_nodes) * omega

        if gamma_real is None:
            gamma_real_tensor = torch.ones(num_nodes) * (-0.1)
        else:
            gamma_real_tensor = (
                gamma_real
                if isinstance(gamma_real, torch.Tensor)
                else torch.ones(num_nodes) * gamma_real
            )

        if gamma_imag is None:
            gamma_imag_tensor = torch.ones(num_nodes) * 0.0
        else:
            gamma_imag_tensor = (
                gamma_imag
                if isinstance(gamma_imag, torch.Tensor)
                else torch.ones(num_nodes) * gamma_imag
            )

        self.register_buffer("lambda_param", lambda_tensor)
        self.register_buffer("omega_param", omega_tensor)
        self.register_buffer("gamma_real", gamma_real_tensor)
        self.register_buffer("gamma_imag", gamma_imag_tensor)

        self.gain_rec = 1. / math.sqrt(self.num_nodes)

        self.i2h = torch.nn.Linear(num_input, num_nodes)
        self.h2h = torch.nn.Linear(num_nodes * 2, num_nodes)
        self.h2o = torch.nn.Linear(num_nodes * 2, num_output)

    def _rhs(self, z_real, z_imag, i2h_t):
        z_state = torch.cat([z_real, z_imag], dim=1)
        pre_act = i2h_t + self.gain_rec * self.h2h(z_state)
        if self.use_tanh:
            input_force = self.alpha * torch.tanh(pre_act)
        else:
            input_force = self.alpha * pre_act

        dz_real = self.lambda_param * z_real - self.omega_param * z_imag + input_force
        dz_imag = self.lambda_param * z_imag + self.omega_param * z_real
        if not self.linear_dynamics:
            r2 = z_real * z_real + z_imag * z_imag
            dz_real = dz_real + (self.gamma_real * z_real - self.gamma_imag * z_imag) * r2
            dz_imag = dz_imag + (self.gamma_real * z_imag + self.gamma_imag * z_real) * r2
        return dz_real, dz_imag

    def _step_from_i2h(self, z_real, z_imag, i2h_t):
        h = self.h
        if self.integrator == "euler":
            for _ in range(self.substeps):
                dr, di = self._rhs(z_real, z_imag, i2h_t)
                z_real = z_real + h * dr
                z_imag = z_imag + h * di
        else:
            half_h = 0.5 * h
            sixth_h = h / 6.0
            for _ in range(self.substeps):
                k1r, k1i = self._rhs(z_real, z_imag, i2h_t)
                k2r, k2i = self._rhs(z_real + half_h * k1r, z_imag + half_h * k1i, i2h_t)
                k3r, k3i = self._rhs(z_real + half_h * k2r, z_imag + half_h * k2i, i2h_t)
                k4r, k4i = self._rhs(z_real + h * k3r, z_imag + h * k3i, i2h_t)
                z_real = z_real + sixth_h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
                z_imag = z_imag + sixth_h * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        return z_real, z_imag

    def dynamics_step(self, z_real, z_imag, input_t):
        return self._step_from_i2h(z_real, z_imag, self.i2h(input_t))

    def forward(self, batch, random_init=None, record=False):
        batch_size = batch.size(1)
        num_timesteps = batch.size(0)
        device = batch.device
        dtype = batch.dtype

        ret = {}

        if record:
            rec_z_real = torch.zeros(
                batch_size, num_timesteps, self.num_nodes, device=device, dtype=dtype
            )
            rec_z_imag = torch.zeros(
                batch_size, num_timesteps, self.num_nodes, device=device, dtype=dtype
            )
            ret['rec_z_real'] = rec_z_real
            ret['rec_z_imag'] = rec_z_imag

        if random_init is not None:
            z_real = torch.randn(batch_size, self.num_nodes, device=device, dtype=dtype) * random_init
            z_imag = torch.randn(batch_size, self.num_nodes, device=device, dtype=dtype) * random_init
        else:
            z_real = torch.zeros(batch_size, self.num_nodes, device=device, dtype=dtype)
            z_imag = torch.zeros(batch_size, self.num_nodes, device=device, dtype=dtype)

        i2h_all = self.i2h(batch)
        if (
            not record
            and batch.device.type == "cpu"
            and batch.dtype in (torch.float32, torch.float64)
            and slon_fast.is_available()
        ):
            z_real, z_imag = slon_fast.SLONFastCPUFn.apply(
                i2h_all,
                z_real,
                z_imag,
                self.h2h.weight,
                self.h2h.bias,
                self.lambda_param,
                self.omega_param,
                self.gamma_real,
                self.gamma_imag,
                self.gain_rec,
                self.alpha,
                self.h,
                self.use_tanh,
                self.linear_dynamics,
                self.integrator == "rk4",
                self.substeps,
            )
        else:
            for t in range(num_timesteps):
                z_real, z_imag = self._step_from_i2h(z_real, z_imag, i2h_all[t])

                if record:
                    rec_z_real[:, t, :] = z_real
                    rec_z_imag[:, t, :] = z_imag

        z_features = torch.cat([z_real, z_imag], dim=1)
        output = self.h2o(z_features)

        ret['output'] = output
        return ret
