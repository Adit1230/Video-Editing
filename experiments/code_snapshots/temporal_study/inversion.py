"""Fixed-point solver independent of model and tensor backend."""
import math


def validate_fixed_point(iterations, relaxation):
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError('inversion_iterations must be a positive integer.')
    if isinstance(relaxation, bool) or not isinstance(relaxation, (int, float)) or not math.isfinite(relaxation) or not 0 < relaxation <= 1:
        raise ValueError('inversion_relaxation must be finite and in (0, 1].')


def fixed_point_solve(previous, predict_noise, invert_step, iterations, relaxation=1., trace=None, anderson=0):
    """Solve x = inverse_DDIM(previous, epsilon(x, t)).

    The cleaner latent `previous` stays fixed throughout the solve. The first
    guess is that latent. `predict_noise(guess, final_iteration)` lets the caller
    record attention ONLY on the final model evaluation. No warm-start or extra
    post-solve UNet call is hidden in the iteration count. Returned maps therefore
    correspond to the last evaluated guess, before its final fixed-point update.

    anderson=0 is the plain damped iteration. anderson=m > 0 mixes the last m residuals (Anderson acceleration, type II,
    damping = relaxation) to reach a much smaller residual in the same number of model calls.
    """
    validate_fixed_point(iterations, relaxation)
    if isinstance(anderson, bool) or not isinstance(anderson, int) or anderson < 0:
        raise ValueError('anderson must be a non-negative integer.')
    guess = previous
    history_x, history_f = [], []
    for iteration in range(iterations):
        noise = predict_noise(guess, iteration == iterations - 1)
        proposal = invert_step(noise, previous)
        updated = (1-relaxation) * guess + relaxation * proposal
        if anderson:
            import torch   # only the accelerated path needs tensors
            residual = proposal - guess
            history_x.append(guess.reshape(-1).float()); history_f.append(residual.reshape(-1).float())
            history_x, history_f = history_x[-(anderson + 1):], history_f[-(anderson + 1):]
            if len(history_f) > 1:
                dx = torch.stack([b - a for a, b in zip(history_x[:-1], history_x[1:])], 1)
                df = torch.stack([b - a for a, b in zip(history_f[:-1], history_f[1:])], 1)
                gamma = torch.linalg.lstsq(df, history_f[-1][:, None]).solution[:, 0]
                correction = ((dx + relaxation * df) @ gamma).reshape(guess.shape).to(guess.dtype)
                updated = updated - correction
        if trace is not None:  # diagnostics only: relative size of each update, to see whether the iteration converges
            trace.append(float((updated - guess).float().norm() / guess.float().norm().clamp_min(1e-8)))
        guess = updated
    return guess
