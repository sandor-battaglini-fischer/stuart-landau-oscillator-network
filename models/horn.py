import math

import torch


class HORN(torch.nn.Module):

    def __init__(
        self,
        num_input,
        num_nodes,
        num_output,
        h,
        alpha,
        omega,
        gamma,
        use_tanh=True,
        integrator="euler",
        substeps=1,
        readout_velocity=True,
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
        self.omega = omega
        self.gamma = gamma
        self.use_tanh = use_tanh
        self.integrator = integrator
        self.substeps = int(substeps)
        self.readout_velocity = bool(readout_velocity)

        self.omega_factor = omega * omega
        self.gamma_factor = 2.0 * gamma
        self.gain_rec = 1.0 / math.sqrt(self.num_nodes)

        self.i2h = torch.nn.Linear(num_input, num_nodes)
        self.h2h = torch.nn.Linear(num_nodes, num_nodes)
        readout_dim = num_nodes * 2 if self.readout_velocity else num_nodes
        self.h2o = torch.nn.Linear(readout_dim, num_output)

    def _forcing(self, y_t, i2h_t):
        pre_act = i2h_t + self.gain_rec * self.h2h(y_t)
        if self.use_tanh:
            return self.alpha * torch.tanh(pre_act)
        return self.alpha * pre_act

    def _rhs(self, x_t, y_t, i2h_t):
        dx = y_t
        dy = self._forcing(y_t, i2h_t) - self.omega_factor * x_t - self.gamma_factor * y_t
        return dx, dy

    def dynamics_step(self, x_t, y_t, input_t):
        i2h_t = self.i2h(input_t)
        h = self.h
        if self.integrator == "euler":
            for _ in range(self.substeps):
                forcing = self._forcing(y_t, i2h_t)
                y_t = y_t + h * (forcing - self.omega_factor * x_t - self.gamma_factor * y_t)
                x_t = x_t + h * y_t
        else:
            half_h = 0.5 * h
            sixth_h = h / 6.0
            for _ in range(self.substeps):
                k1x, k1y = self._rhs(x_t, y_t, i2h_t)
                k2x, k2y = self._rhs(x_t + half_h * k1x, y_t + half_h * k1y, i2h_t)
                k3x, k3y = self._rhs(x_t + half_h * k2x, y_t + half_h * k2y, i2h_t)
                k4x, k4y = self._rhs(x_t + h * k3x, y_t + h * k3y, i2h_t)
                x_t = x_t + sixth_h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
                y_t = y_t + sixth_h * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        return x_t, y_t

    def forward(self, batch, random_init=None, record=False):
        batch_size = batch.size(1)
        num_timesteps = batch.size(0)
        device = batch.device
        dtype = batch.dtype

        ret = {}

        if record:
            rec_x_t = torch.zeros(
                batch_size, num_timesteps, self.num_nodes, device=device, dtype=dtype
            )
            rec_y_t = torch.zeros(
                batch_size, num_timesteps, self.num_nodes, device=device, dtype=dtype
            )
            ret["rec_x_t"] = rec_x_t
            ret["rec_y_t"] = rec_y_t

        if random_init is not None:
            x_t = torch.randn(batch_size, self.num_nodes, device=device, dtype=dtype) * random_init
            y_t = torch.randn(batch_size, self.num_nodes, device=device, dtype=dtype) * random_init
        else:
            x_t = torch.zeros(batch_size, self.num_nodes, device=device, dtype=dtype)
            y_t = torch.zeros(batch_size, self.num_nodes, device=device, dtype=dtype)

        for t in range(num_timesteps):
            x_t, y_t = self.dynamics_step(x_t, y_t, batch[t])

            if record:
                rec_x_t[:, t, :] = x_t
                rec_y_t[:, t, :] = y_t

        readout_state = torch.cat([x_t, y_t], dim=1) if self.readout_velocity else x_t
        output = self.h2o(readout_state)
        ret["output"] = output
        return ret
