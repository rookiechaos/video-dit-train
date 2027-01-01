import torch


class XlaAdamW(torch.optim.AdamW):
    """AdamW with a device-side update gate and standard checkpoint state."""

    @torch.no_grad()
    def step_if_finite(self, finite: torch.Tensor, learning_rate: torch.Tensor) -> None:
        """Update from a scalar finite-gradient flag without reading it on the host."""
        for group in self.param_groups:
            if group["amsgrad"] or group["maximize"] or group["differentiable"]:
                raise ValueError("Device-gated AdamW requires the standard minimizing update.")
            beta1, beta2 = group["betas"]
            decay = 1.0 - learning_rate * group["weight_decay"]
            eps = group["eps"]

            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if not state:
                    # Initialize zero moments at the first attempt with a gradient.
                    # The gate leaves them and the step counter at zero on a skip.
                    state["step"] = torch.zeros((), device=param.device, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)

                step = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                gradient = torch.where(finite, param.grad, 0.0)
                next_step = step + 1
                next_exp_avg = exp_avg.lerp(gradient, 1.0 - beta1)
                next_exp_avg_sq = exp_avg_sq.mul(beta2).addcmul(gradient, gradient, value=1.0 - beta2)
                correction1 = 1.0 - beta1**next_step
                correction2 = 1.0 - beta2**next_step
                denominator = next_exp_avg_sq.sqrt() / correction2.sqrt() + eps
                update = (learning_rate / correction1) * (next_exp_avg / denominator)
                next_param = param * decay - update

                param.copy_(torch.where(finite, next_param, param))
                step.copy_(torch.where(finite, next_step, step))
                exp_avg.copy_(torch.where(finite, next_exp_avg, exp_avg))
                exp_avg_sq.copy_(torch.where(finite, next_exp_avg_sq, exp_avg_sq))


class XlaLRSchedule:
    """Run a single-group LambdaLR schedule using a device-side successful-step count."""

    def __init__(self, scheduler: torch.optim.lr_scheduler.LambdaLR, attempts: int, device: torch.device):
        self.scheduler = scheduler
        self.start_state = scheduler.state_dict()
        start_epoch = scheduler.last_epoch
        self.rates = [float(scheduler.optimizer.param_groups[0]["lr"])]
        self.rates.extend(
            scheduler.base_lrs[0] * scheduler.lr_lambdas[0](start_epoch + offset)
            for offset in range(1, attempts + 1)
        )
        self.device_rates = torch.tensor(self.rates, dtype=torch.float32, device=device)
        self.updates = torch.zeros(1, dtype=torch.long, device=device)

    def rate(self) -> torch.Tensor:
        return self.device_rates.gather(0, self.updates).squeeze(0)

    def advance(self, finite: torch.Tensor) -> None:
        self.updates.add_(finite.to(self.updates.dtype))

    def sync_host(self) -> int:
        """Publish scheduler state and return the successful updates since device setup."""
        updates = int(self.updates.item())
        if updates:
            rate = self.rates[updates]
            self.scheduler.optimizer.param_groups[0]["lr"] = rate
            self.scheduler.load_state_dict({
                **self.start_state,
                "last_epoch": self.start_state["last_epoch"] + updates,
                "_step_count": self.start_state["_step_count"] + updates,
                "_last_lr": [rate],
            })
        return updates
