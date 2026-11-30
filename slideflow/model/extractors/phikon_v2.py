import timm
import torch

from ._factory_torch import TorchFeatureExtractor
from .virchow2 import _load_checkpoint_state_dict


# -----------------------------------------------------------------------------

def _convert_hf_dinov2_to_timm(hf_sd: dict, num_layers: int = 24) -> dict:
    """Convert a Hugging Face ``Dinov2Model`` state dict (``owkin/phikon-v2``)
    to the equivalent ``timm`` ``vit_large_patch16_224`` state dict.

    If the input dictionary already uses ``timm`` keys (e.g., ``cls_token``),
    it is returned unchanged.
    """
    if 'embeddings.cls_token' not in hf_sd:
        return hf_sd

    timm_sd = {
        'cls_token': hf_sd['embeddings.cls_token'],
        'pos_embed': hf_sd['embeddings.position_embeddings'],
        'patch_embed.proj.weight': hf_sd['embeddings.patch_embeddings.projection.weight'],
        'patch_embed.proj.bias': hf_sd['embeddings.patch_embeddings.projection.bias'],
        'norm.weight': hf_sd['layernorm.weight'],
        'norm.bias': hf_sd['layernorm.bias'],
    }
    for i in range(num_layers):
        p = f'encoder.layer.{i}'
        t = f'blocks.{i}'
        timm_sd[f'{t}.norm1.weight'] = hf_sd[f'{p}.norm1.weight']
        timm_sd[f'{t}.norm1.bias'] = hf_sd[f'{p}.norm1.bias']
        timm_sd[f'{t}.norm2.weight'] = hf_sd[f'{p}.norm2.weight']
        timm_sd[f'{t}.norm2.bias'] = hf_sd[f'{p}.norm2.bias']
        timm_sd[f'{t}.attn.qkv.weight'] = torch.cat(
            [
                hf_sd[f'{p}.attention.attention.query.weight'],
                hf_sd[f'{p}.attention.attention.key.weight'],
                hf_sd[f'{p}.attention.attention.value.weight'],
            ],
            dim=0,
        )
        timm_sd[f'{t}.attn.qkv.bias'] = torch.cat(
            [
                hf_sd[f'{p}.attention.attention.query.bias'],
                hf_sd[f'{p}.attention.attention.key.bias'],
                hf_sd[f'{p}.attention.attention.value.bias'],
            ],
            dim=0,
        )
        timm_sd[f'{t}.attn.proj.weight'] = hf_sd[f'{p}.attention.output.dense.weight']
        timm_sd[f'{t}.attn.proj.bias'] = hf_sd[f'{p}.attention.output.dense.bias']
        timm_sd[f'{t}.ls1.gamma'] = hf_sd[f'{p}.layer_scale1.lambda1']
        timm_sd[f'{t}.ls2.gamma'] = hf_sd[f'{p}.layer_scale2.lambda1']
        timm_sd[f'{t}.mlp.fc1.weight'] = hf_sd[f'{p}.mlp.fc1.weight']
        timm_sd[f'{t}.mlp.fc1.bias'] = hf_sd[f'{p}.mlp.fc1.bias']
        timm_sd[f'{t}.mlp.fc2.weight'] = hf_sd[f'{p}.mlp.fc2.weight']
        timm_sd[f'{t}.mlp.fc2.bias'] = hf_sd[f'{p}.mlp.fc2.bias']
    return timm_sd


class PhikonV2Features(TorchFeatureExtractor):
    """Phikon-v2 pretrained pathology foundation model feature extractor.

    Phikon-v2 is a 307M-parameter Vision Transformer (``ViT-L/16``, 24 layers,
    16 heads, 1024-dim) trained by Owkin via DINOv2 on the PANCAN-XL dataset
    (>456M histology tiles from >58K whole-slide images across 30+ cancer sites).

    Unlike gated checkpoints, ``owkin/phikon-v2`` weights are openly hosted on
    Hugging Face and are loaded directly into ``timm`` (via ``huggingface_hub``
    + ``safetensors``) without requiring ``transformers`` as an extra dependency.

    Feature dimensions: 1024

    Manuscript: Filiot, A., et al. (2024). Phikon-v2, A large and public feature
    extractor for biomarker prediction. arXiv preprint arXiv:2409.09173.

    Hugging Face: https://huggingface.co/owkin/phikon-v2

    """

    tag = 'phikon_v2'
    license = (
        "Owkin non-commercial license. "
        "Please see https://huggingface.co/owkin/phikon-v2/blob/main/LICENSE.pdf."
    )
    citation = """
@misc{filiot2024phikonv2largepublicfeature,
      title={Phikon-v2, A large and public feature extractor for biomarker prediction},
      author={Alexandre Filiot and Paul Jacob and Alice Mac Kain and Charlie Saillard},
      year={2024},
      eprint={2409.09173},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2409.09173},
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

        self.model = timm.create_model(
            "vit_large_patch16_224",
            pretrained=False,
            img_size=224,
            patch_size=16,
            init_values=1.0,
            num_classes=0,
            dynamic_img_size=True,
        )

        if weights is not None:
            raw_sd = _load_checkpoint_state_dict(weights, self.device)
            self.model.load_state_dict(
                _convert_hf_dinov2_to_timm(raw_sd), strict=True
            )
        elif pretrained:
            try:
                from huggingface_hub import hf_hub_download
                ckpt_path = hf_hub_download(
                    repo_id="owkin/phikon-v2",
                    filename="model.safetensors",
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to download Phikon-v2 weights from Hugging Face "
                    "('owkin/phikon-v2'). Check network connectivity or supply "
                    "a local checkpoint via `weights='/path/to/model.safetensors'`."
                ) from exc
            raw_sd = _load_checkpoint_state_dict(ckpt_path, self.device)
            self.model.load_state_dict(
                _convert_hf_dinov2_to_timm(raw_sd), strict=True
            )

        self.model.to(self.device)
        self.model.eval()

        # ---------------------------------------------------------------------
        self.num_features = 1024
        self.transform = self.build_transform(
            img_size=224,
            interpolation='bicubic',
        )
        self.preprocess_kwargs = dict(standardize=False)

    def dump_config(self):
        """Return configuration parameters to reconstruct this extractor."""
        return self._dump_config(
            class_name='slideflow.model.extractors.phikon_v2.PhikonV2Features',
            weights=self._weights,
        )
