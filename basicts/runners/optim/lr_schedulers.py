# define more learning rate shedulers here

import math
from functools import partial

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau

__all__ = ['CosineWarmup', 'CosineWarmupRestarts', 'ReduceLROnPlateauWrapper']


class CosineWarmup(LambdaLR):
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function between the
    initial lr set in the optimizer to 0, after a warmup period during which it increases linearly between 0 and the
    initial lr set in the optimizer.
    
    Modified from https://github.com/huggingface/transformers/blob/v4.46.0/src/transformers/optimization.py#L144

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        num_training_steps (`int`):
            The total number of training steps.
        num_cycles (`float`, *optional*, defaults to 0.5):
            The number of waves in the cosine schedule (the defaults is to just decrease from the max value to 0
            following a half-cosine).
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """
    def __init__(self,  optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int, num_cycles: float = 0.5, last_epoch: int = -1):
        lr_lambda = partial(
                self._get_cosine_schedule_with_warmup_lr_lambda,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
                num_cycles=num_cycles,
            )
        super().__init__(optimizer, lr_lambda, last_epoch)

    @staticmethod
    def _get_cosine_schedule_with_warmup_lr_lambda(current_step: int, *, num_warmup_steps: int, num_training_steps: int, num_cycles: float):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))


class CosineWarmupRestarts(LambdaLR):
    """
    Create a schedule with a learning rate that decreases following the values of the cosine function between the
    initial lr set in the optimizer to 0, with several hard restarts, after a warmup period during which it increases
    linearly between 0 and the initial lr set in the optimizer.

    # Modified from https://github.com/huggingface/transformers/blob/c2820c94916e34baf4486accae74760972183a2f/src/transformers/optimization.py#L144

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        num_training_steps (`int`):
            The total number of training steps.
        num_cycles (`int`, *optional*, defaults to 1):
            The number of hard restarts to use.
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """
    def __init__(self, optimizer: Optimizer, num_warmup_steps: int, num_training_steps: int, num_cycles: int = 1, last_epoch: int = -1):
        lr_lambda = partial(
                self._get_cosine_with_hard_restarts_schedule_with_warmup_lr_lambda,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps,
                num_cycles=num_cycles,
            )
        super().__init__(optimizer, lr_lambda, last_epoch)

    @staticmethod
    def _get_cosine_with_hard_restarts_schedule_with_warmup_lr_lambda(
        current_step: int, *, num_warmup_steps: int, num_training_steps: int, num_cycles: int
    ):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        if progress >= 1.0:
            return 0.0
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * ((float(num_cycles) * progress) % 1.0))))


class ReduceLROnPlateauWrapper(ReduceLROnPlateau):
    """
    Wrapper for ReduceLROnPlateau that stores the last metric value and allows step() to be called without metric.
    
    This is needed because BasicTS runner calls scheduler.step() before validation completes.
    This wrapper stores the metric from the previous epoch and uses it when step() is called.
    
    Usage:
        In config:
            CFG.TRAIN.LR_SCHEDULER.TYPE = "ReduceLROnPlateauWrapper"
            CFG.TRAIN.LR_SCHEDULER.PARAM = {
                "mode": "min",
                "factor": 0.5,
                "patience": 5,
                "min_lr": 1e-6
            }
        
        The runner will call scheduler.step(metric) after validation (if overridden) 
        or scheduler.step() will use the stored metric.
    """
    def __init__(self, optimizer, mode='min', factor=0.1, patience=10, 
                 threshold=1e-4, threshold_mode='rel', cooldown=0, 
                 min_lr=0, eps=1e-8, verbose=False):
        super().__init__(optimizer, mode=mode, factor=factor, patience=patience,
                        threshold=threshold, threshold_mode=threshold_mode,
                        cooldown=cooldown, min_lr=min_lr, eps=eps, verbose=verbose)
        self.last_metric = None
        self.step_without_metric = False
    
    def step(self, metrics=None, epoch=None):
        """Override step to handle both cases: with and without metric."""
        if metrics is not None:
            # Normal case: metric provided
            self.last_metric = metrics
            super().step(metrics, epoch)
        elif self.last_metric is not None:
            # Fallback: use stored metric from previous epoch
            # Note: This happens when runner calls step() before validation
            # The metric will be updated in on_epoch_end hook
            super().step(self.last_metric, epoch)
        else:
            # First epoch: no metric yet, skip
            if self.verbose:
                print("[ReduceLROnPlateauWrapper] No metric available yet, skipping step()")
