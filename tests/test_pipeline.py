"""CPU regression tests for SemanticEditPipeline.

The pipeline is built from tiny, randomly initialised diffusers/transformers modules, so the suite runs in seconds on
CPU and needs no downloads. Run with `pytest tests`.
"""
import inspect
import warnings
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers import AutoencoderKL, DDIMScheduler, HeunDiscreteScheduler, UNet2DConditionModel
from transformers import CLIPTextConfig, CLIPTextModel

from semdiffusers import SemanticEditPipeline


class TinyTokenizer:
    """Word-level stand-in for CLIPTokenizer; the pipeline only uses `input_ids` and `model_max_length`."""

    model_max_length = 16

    def __call__(self, text, padding="max_length", max_length=None, truncation=False, return_tensors="pt"):
        texts = [text] if isinstance(text, str) else list(text)
        length = max_length or self.model_max_length
        rows = []
        for t in texts:
            ids = [0] + [3 + zlib.crc32(w.encode()) % 90 for w in t.split()] + [2]
            rows.append((ids + [1] * length)[:length])
        return SimpleNamespace(input_ids=torch.tensor(rows))

    def batch_decode(self, ids):
        return [""] * len(ids)


def make_pipe(scheduler_cls=DDIMScheduler, dtype=torch.float32):
    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64),
        layers_per_block=1,
        sample_size=8,
        in_channels=4,
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
    )
    vae = AutoencoderKL(
        block_out_channels=[32, 64],
        in_channels=3,
        out_channels=3,
        down_block_types=["DownEncoderBlock2D", "DownEncoderBlock2D"],
        up_block_types=["UpDecoderBlock2D", "UpDecoderBlock2D"],
        latent_channels=4,
    )
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            bos_token_id=0,
            eos_token_id=2,
            pad_token_id=1,
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            vocab_size=100,
            max_position_embeddings=TinyTokenizer.model_max_length,
        )
    )
    for module in (unet, vae, text_encoder):
        module.to(dtype).eval()
    scheduler = scheduler_cls(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # disabled safety checker
        return SemanticEditPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=TinyTokenizer(),
            unet=unet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
        )


@pytest.fixture(scope="module")
def pipe():
    return make_pipe()


def run(pipe, **kwargs):
    kwargs.setdefault("prompt", "a photo of a face")
    kwargs.setdefault("num_inference_steps", 4)
    generator = torch.Generator().manual_seed(0)
    return pipe(height=64, width=64, output_type="np", generator=generator, **kwargs).images


def test_semantic_guidance_changes_the_image(pipe):
    plain = run(pipe)
    edited = run(pipe, editing_prompt=["glasses"], edit_warmup_steps=0)
    assert np.isfinite(edited).all()
    assert np.abs(edited - plain).max() > 1e-4


def test_default_edit_parameters(pipe):
    params = inspect.signature(SemanticEditPipeline.__call__).parameters
    assert params["edit_guidance_scale"].default == 5
    assert params["edit_threshold"].default == 0.9
    # edit_threshold used to default to None, which crashed in torch.quantile
    assert np.isfinite(run(pipe, editing_prompt=["glasses"], edit_warmup_steps=1)).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_precision(dtype):
    half_pipe = make_pipe(dtype=dtype)
    try:
        images = run(half_pipe, editing_prompt=["glasses"], edit_warmup_steps=1)
    except RuntimeError as err:
        if "not implemented for" in str(err):
            pytest.skip(f"{dtype} is not supported by this CPU build of torch: {err}")
        raise
    assert np.isfinite(images).all()


def test_no_nan_when_warmed_up_concepts_have_zero_weight(pipe):
    images = run(
        pipe,
        num_inference_steps=6,
        editing_prompt=["glasses", "smile"],
        edit_warmup_steps=[1, 4],
        edit_weights=[0.0, 1.0],
    )
    assert np.isfinite(images).all()


def test_no_nan_after_cooldown_during_staggered_warmup(pipe):
    images = run(
        pipe,
        num_inference_steps=6,
        editing_prompt=["glasses", "smile"],
        edit_warmup_steps=[0, 4],
        edit_cooldown_steps=[2, 100],
    )
    assert np.isfinite(images).all()


def test_list_negative_prompt_with_batch(pipe):
    images = run(
        pipe,
        prompt=["a photo of a face", "a photo of a person"],
        negative_prompt=["blurry", "hat"],
        editing_prompt=["glasses"],
        edit_warmup_steps=1,
    )
    assert images.shape[0] == 2
    assert np.isfinite(images).all()


def test_precomputed_edit_embeddings_match_editing_prompts(pipe):
    kwargs = dict(
        prompt=["a photo of a face", "a photo of a person"],
        edit_warmup_steps=0,
        edit_guidance_scale=[3.0, 7.0],
        edit_threshold=[0.9, 0.8],
        reverse_editing_direction=[False, True],
    )
    from_prompts = run(pipe, editing_prompt=["glasses", "smile"], **kwargs)
    with torch.no_grad():
        embeddings = pipe.text_encoder(pipe.tokenizer(["glasses", "smile"]).input_ids)[0]
    from_embeddings = run(pipe, editing_prompt_prompt_embeddings=embeddings, **kwargs)
    np.testing.assert_allclose(from_embeddings, from_prompts, atol=1e-5)


def test_warns_when_guidance_scale_disables_semantic_guidance(pipe):
    with pytest.warns(UserWarning, match="guidance_scale > 1"):
        run(pipe, guidance_scale=1.0, editing_prompt=["glasses"])


def test_second_order_scheduler():
    heun_pipe = make_pipe(scheduler_cls=HeunDiscreteScheduler)
    images = run(heun_pipe, editing_prompt=["glasses"], edit_warmup_steps=1)
    assert np.isfinite(images).all()
