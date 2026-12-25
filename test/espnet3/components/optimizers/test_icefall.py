import pytest
import torch

from espnet3.components.optimizers.icefall import RecipeScaledAdam


def test_recipe_scaled_adam_accepts_the_template_zero_weight_decay():
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = RecipeScaledAdam([parameter], lr=0.045, weight_decay=0.0)
    assert optimizer.param_groups[0]["lr"] == 0.045


def test_recipe_scaled_adam_rejects_weight_decay():
    with pytest.raises(ValueError, match="weight_decay"):
        RecipeScaledAdam([torch.nn.Parameter(torch.zeros(1))], weight_decay=0.1)
