import timm
import torch
from timm.layers import SwiGLUPacked

from ._factory_torch import TorchFeatureExtractor


# -----------------------------------------------------------------------------

def _load_checkpoint_state_dict(weights, device):
    """Load a local PyTorch or Safetensors checkpoint state dict."""
    weights_str = str(weights)
    if weights_str.endswith('.safetensors'):
        from safetensors.torch import load_file
        sd = load_file(weights_str, device=str(device))
    else:
        sd = torch.load(weights_str, map_location=device)
    if isinstance(sd, dict):
        if 'state_dict' in sd and isinstance(sd['state_dict'], dict):
            sd = sd['state_dict']
        elif 'model' in sd and isinstance(sd['model'], dict):
            sd = sd['model']
    return sd


class Virchow2Features(TorchFeatureExtractor):
    """Virchow2 pretrained pathology foundation model feature extractor.

    Virchow2 is a 632M-parameter Vision Transformer (``ViT-H/14`` with 4
    register tokens, SwiGLU MLP, and SiLU activations) developed by Paige and
    Microsoft Research, pretrained via DINOv2 on 3.1M clinical whole-slide
    images across 17+ tissue types and multiple magnifications.

    The model outputs ``1`` class token, ``4`` register tokens, and ``256``
    patch tokens (at ``224x224``). Following the official specification,
    ``mode='full'`` (default) concatenates the class token with the mean of
    the patch tokens (skipping the 4 register tokens at indices ``1:5``),
    producing a **2560-dimensional** embedding. ``mode='cls'`` returns the
    **1280-dimensional** class token only.

    Feature dimensions: 2560 (``mode='full'``) or 1280 (``mode='cls'``)

    Manuscript: Zimmermann, E., et al. (2024). Virchow2: Scaling Self-Supervised
    Mixed Magnification Models in Pathology. arXiv preprint arXiv:2408.00738.

    Hugging Face: https://huggingface.co/paige-ai/Virchow2

    """

    tag = 'virchow2'
    license = (
        "CC-BY-NC-ND 4.0 (non-commercial research use). "
        "Please see https://huggingface.co/paige-ai/Virchow2."
    )
    citation = """
@misc{zimmermann2024virchow2scalingselfsupervisedmixed,
      title={Virchow2: Scaling Self-Supervised Mixed Magnification Models in Pathology},
      author={Eric Zimmermann and Eugene Vorontsov and Julian Viret and Adam Casson and Michal Zelechowski and George Shaikovski and Neil Tenenholtz and James Hall and Thomas Fuchs and Nicolo Fusi and Siqi Liu and Kristen Severson},
      year={2024},
      eprint={2408.00738},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2408.00738},
}
"""

    def __init__(
        self,
        weights=None,
        *,
        mode: str = 'full',
        pretrained: bool = True,
        device=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if mode not in ('full', 'cls'):
            raise ValueError(
                f"Invalid Virchow2 mode '{mode}'. Expected 'full' or 'cls'."
            )

        from slideflow.model import torch_utils

        self.device = torch_utils.get_device(device)
        self._mode = mode
        self._weights = weights

        if weights is None and pretrained:
            try:
                self.model = timm.create_model(
                    "hf-hub:paige-ai/Virchow2",
                    pretrained=True,
                    mlp_layer=SwiGLUPacked,
                    act_layer=torch.nn.SiLU,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to download Virchow2 weights from Hugging Face "
                    "('hf-hub:paige-ai/Virchow2'). Ensure you have requested "
                    "access at https://huggingface.co/paige-ai/Virchow2 and "
                    "authenticated with `huggingface-cli login`, or supply a "
                    "local checkpoint via `weights='/path/to/pytorch_model.bin'`."
                ) from exc
        else:
            self.model = timm.create_model(
                "vit_huge_patch14_224",
                pretrained=False,
                img_size=224,
                patch_size=14,
                init_values=1e-5,
                num_classes=0,
                mlp_ratio=5.3375,
                reg_tokens=4,
                global_pool="",
                mlp_layer=SwiGLUPacked,
                act_layer=torch.nn.SiLU,
            )
            if weights is not None:
                sd = _load_checkpoint_state_dict(weights, self.device)
                self.model.load_state_dict(sd, strict=True)

        self.model.to(self.device)
        self.model.eval()

        # ---------------------------------------------------------------------
        self.num_features = 2560 if mode == 'full' else 1280
        self.transform = self.build_transform(
            img_size=224,
            interpolation='bicubic',
        )
        self.preprocess_kwargs = dict(standardize=False)

    def _process_output(self, output):
        """Extract CLS or CLS + mean(patch_tokens), skipping 4 register tokens."""
        class_token = output[:, 0]       # (B, 1280)
        if self._mode == 'cls':
            return class_token.to(torch.float32)
        patch_tokens = output[:, 5:]     # skip 1 class + 4 register tokens
        embedding = torch.cat([class_token, patch_tokens.mean(1)], dim=-1)
        return embedding.to(torch.float32)

    def dump_config(self):
        """Return configuration parameters to reconstruct this extractor."""
        return self._dump_config(
            class_name='slideflow.model.extractors.virchow2.Virchow2Features',
            weights=self._weights,
            mode=self._mode,
        )
