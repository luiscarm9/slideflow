import timm
import torch
from timm.layers import SwiGLUPacked

from ._factory_torch import TorchFeatureExtractor
from .virchow2 import _load_checkpoint_state_dict


# -----------------------------------------------------------------------------

class UNI2hFeatures(TorchFeatureExtractor):
    """UNI2-h pretrained pathology foundation model feature extractor.

    UNI2-h is a 681M-parameter Vision Transformer (``ViT-H/14`` with 24 layers,
    24 attention heads, 1536 embedding dimensions, SwiGLU MLP, and 8 register
    tokens) developed by Mahmood Lab (Harvard Medical School / Brigham and
    Women's Hospital), pretrained via DINOv2 on >200M pathology tiles from
    >350K whole-slide images.

    Feature dimensions: 1536

    Manuscript: Chen, R. J., et al. (2024). Towards a general-purpose foundation
    model for computational pathology. Nature Medicine 30, 850-862.

    Hugging Face: https://huggingface.co/MahmoodLab/UNI2-h

    """

    tag = 'uni2h'
    license = (
        "CC-BY-NC-ND 4.0 (non-commercial research use). "
        "Please see https://huggingface.co/MahmoodLab/UNI2-h."
    )
    citation = """
@article{chen2024uni,
  title={Towards a general-purpose foundation model for computational pathology},
  author={Chen, Richard J and Ding, Tong and Lu, Ming Y and Williamson, Drew FK and Jaume, Guillaume and Song, Andrew H and Chen, Bowen and Zhang, Andrew and Shao, Daniel and Shaban, Muhammad and Williams, Mane and Oldenburg, Lukas and Weishaupt, Luca L and Wang, Judy J and Vaidya, Anurag and Le, Long Phi and Gerber, Georg and Sahai, Sharifa and Williams, Walt and Mahmood, Faisal},
  journal={Nature Medicine},
  volume={30},
  number={3},
  pages={850--862},
  year={2024},
  publisher={Nature Publishing Group}
}
"""

    _timm_kwargs = {
        'img_size': 224,
        'patch_size': 14,
        'depth': 24,
        'num_heads': 24,
        'init_values': 1e-5,
        'embed_dim': 1536,
        'mlp_ratio': 2.66667 * 2,
        'num_classes': 0,
        'no_embed_class': True,
        'mlp_layer': SwiGLUPacked,
        'act_layer': torch.nn.SiLU,
        'reg_tokens': 8,
        'dynamic_img_size': True,
    }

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
                    "hf-hub:MahmoodLab/UNI2-h",
                    pretrained=True,
                    **self._timm_kwargs,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to download UNI2-h weights from Hugging Face "
                    "('hf-hub:MahmoodLab/UNI2-h'). Ensure you have requested "
                    "access at https://huggingface.co/MahmoodLab/UNI2-h and "
                    "authenticated with `huggingface-cli login`, or supply a "
                    "local checkpoint via `weights='/path/to/pytorch_model.bin'`."
                ) from exc
        else:
            self.model = timm.create_model(
                "vit_giant_patch14_224",
                pretrained=False,
                **self._timm_kwargs,
            )
            if weights is not None:
                sd = _load_checkpoint_state_dict(weights, self.device)
                self.model.load_state_dict(sd, strict=True)

        self.model.to(self.device)
        self.model.eval()

        # ---------------------------------------------------------------------
        self.num_features = 1536
        self.transform = self.build_transform(
            img_size=224,
            interpolation='bilinear',
        )
        self.preprocess_kwargs = dict(standardize=False)

    def dump_config(self):
        """Return configuration parameters to reconstruct this extractor."""
        return self._dump_config(
            class_name='slideflow.model.extractors.uni2h.UNI2hFeatures',
            weights=self._weights,
        )
