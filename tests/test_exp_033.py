import torch

from src.cli.pop_diagnosis import model_config
from src.nn.decoder_threshold import Decoder
from src.nn.variant_019 import build
from src.utils.config import load_config


def test_threshold_starts_identical_and_receives_gradient():
    cfg = load_config("configs/experiments/exp_033.yaml")
    cfg["model"].update(num_centers=2, latent_dim=4, enc_hidden_dim=8)
    cfg["variant"]["mlp"].update(width=10, hidden=16)
    initial = build(model_config(cfg, "mk_mmd"), 7, "cpu")
    model = Decoder(initial)
    x, z = torch.randn(2, 11, 7), torch.randn(2, 14, 7)
    h = model.context(x)
    y = model(h, z)
    torch.testing.assert_close(y, initial(x, z), atol=0, rtol=0)
    y.sum().backward()
    assert all(m.weight.grad.abs().sum() > 0 for m in (model.threshold, model.scale))
    with torch.no_grad():
        model.threshold.bias.fill_(10)
        assert torch.count_nonzero(model.emit(torch.ones_like(y), h)) == 0
