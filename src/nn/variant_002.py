"""Reference model with the original conditional flow decoder."""

from src.nn.pop_autoencoder import PopAutoencoder


class Reference(PopAutoencoder):
    def losses(self, x, generator, counts=None):
        return super().losses(x, generator)

    def generate(self, x, noise, stream):
        return {
            "pop": self.reconstruct_from_population(
                x, x.shape[1], self.steps, self.method, noise=noise
            )
        }


def build(cfg, seed, device, data):
    model = Reference(cfg["preprocess"]["expected_genes"], cfg["model"])
    model.steps = cfg["generation"]["steps"]
    model.method = cfg["generation"]["method"]
    return model.to(device)
