"""ScaledAdam as an ESPnet3 optimizer target."""

from __future__ import annotations

from espnet3.components.optimizers.scaled_adam import ScaledAdam


class RecipeScaledAdam(ScaledAdam):
    """icefall's ScaledAdam, configurable on top of a recipe template.

    Recipe configs are merged over the template, whose Adam defaults include
    ``weight_decay``. ScaledAdam has no weight decay, so the recipe sets it to 0.

    Args:
        params: Parameters or parameter groups.
        weight_decay: Must be 0.
        **kwargs: Arguments of ``ScaledAdam``, e.g. ``lr``, ``clipping_scale``.

    Raises:
        ValueError: If ``weight_decay`` is not 0.

    Examples:
        >>> import torch
        >>> opt = RecipeScaledAdam([torch.nn.Parameter(torch.zeros(2))], lr=0.045)
        >>> opt.defaults["lr"]
        0.045
    """

    def __init__(self, params, weight_decay: float = 0.0, **kwargs):
        """Reject a weight decay and build ScaledAdam."""
        if weight_decay:
            raise ValueError(f"ScaledAdam has no weight_decay: {weight_decay}")
        super().__init__(params, **kwargs)
