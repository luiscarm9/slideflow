import timm
import torch

from ._factory_torch import TorchFeatureExtractor
from .virchow2 import _load_checkpoint_state_dict


# -----------------------------------------------------------------------------

class Hoptimus1Features(TorchFeatureExtractor):
    """H-optimus-1 pretrained pathology foundation model feature extractor.

    H-optimus-1 is a 1.1B-parameter Vision Transformer (``ViT-g/14`` with 4
    register tokens, DINOv2 architecture) trained by Bioptimus on over 1M
    histology whole-slide images across diverse organs and clinical centers.

    Recommended tile input: ``224x224`` RGB tiles at ``0.5 um/px`` (20x),
    normalized with Bioptimus pathology statistics
    ``mean=(0.707223, 0.578729, 0.703617)`` and
    ``std=(0.211883, 0.230117, 0.177517)``.

    Feature dimensions: 1536

    Model Card: https://huggingface.co/bioptimus/H-optimus-1

    """

    tag = 'hoptimus1'
    license = (
        "CC-BY-NC-ND 4.0 (non-commercial research use). "
        "Please see https://huggingface.co/bioptimus/H-optimus-1."
    )
    citation = """
@software{hoptimus1,
  author = {Bioptimus},
  title = {H-optimus-1},
  url = {https://huggingface.co/bioptimus/H-optimus-1},
  year = {2025},
}
"""

    def __init__(
        self,
        weights=None,
        *,
        pretrained: bool = True,
        device=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        from slideflow.model import torch_utils

        self.device = torch_utils.get_device(device)
        self._weights = weights

        if weights is None and pretrained:
            try:
                self.model = timm.create_model(
                    "hf-hub:bioptimus/H-optimus-1",
                    pretrained=True,
                    init_values=1e-5,
                    dynamic_img_size=False,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to download H-optimus-1 weights from Hugging Face "
                    "('hf-hub:bioptimus/H-optimus-1'). Ensure you have "
                    "requested access at https://huggingface.co/bioptimus/H-optimus-1 "
                    "and authenticated with `huggingface-cli login`, or supply a "
                    "local checkpoint via `weights='/path/to/model.safetensors'`."
                ) from exc
        else:
            self.model = timm.create_model(
                "vit_giant_patch14_reg4_dinov2",
                pretrained=False,
                img_size=224,
                init_values=1e-5,
                num_classes=0,
                dynamic_img_size=False,
            )
            if weights is not None:
                sd = _load_checkpoint_state_dict(weights, self.device)
                self.model.load_state_dict(sd, strict=True)

        self.model.to(self.device)
        self.model.eval()

        # ---------------------------------------------------------------------
        self.num_features = 1536
        self.transform = self.build_transform(
            norm_mean=(0.707223, 0.578729, 0.703617),
            norm_std=(0.211883, 0.230117, 0.177517),
            img_size=224,
        )
        self.preprocess_kwargs = dict(standardize=False)

    def dump_config(self):
        """Return configuration parameters to reconstruct this extractor."""
        return self._dump_config(
            class_name='slideflow.model.extractors.hoptimus1.Hoptimus1Features',
            weights=self._weights,
        )
