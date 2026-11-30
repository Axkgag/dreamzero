from types import SimpleNamespace

import torch
import torch.nn as nn

from groot.vla.model.vggt_3d_wam.model import VGGT3DWAMModel


class _StubVideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = nn.Linear(2, 2)
        self.rgb_encoder = nn.Linear(2, 2)


class _ScaleDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, latent, output_time, output_size):
        del output_time, output_size
        return latent * self.scale


def _stub_model(
    decoder_only: bool = True,
    train_rgb_path: bool = False,
    train_geometry_decoders: bool = False,
) -> VGGT3DWAMModel:
    model = VGGT3DWAMModel.__new__(VGGT3DWAMModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        decoder_only_diagnostic=decoder_only,
        decoder_only_train_rgb_path=train_rgb_path,
        decoder_only_train_geometry_decoders=train_geometry_decoders,
    )
    model.backbone = nn.Linear(2, 2)
    model.video_encoder = _StubVideoEncoder()
    model.video_decoder = nn.Linear(2, 2)
    model.metric_encoder = nn.Linear(2, 2)
    model.metric_decoder = nn.Linear(2, 2)
    model.pointmap_decoder = nn.Linear(2, 2)
    model.lpips_loss = None
    return model


def test_decoder_only_freezes_everything_except_video_decoder():
    model = _stub_model()
    summary = model.configure_decoder_only_diagnostic()

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert trainable_names == {
        "video_decoder.weight",
        "video_decoder.bias",
    }
    assert summary["trainable_parameters"] == sum(
        parameter.numel() for parameter in model.video_decoder.parameters()
    )


def test_rgb_path_diagnostic_unfreezes_rgb_encoder_and_decoder():
    model = _stub_model(train_rgb_path=True)
    summary = model.configure_decoder_only_diagnostic()

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert trainable_names == {
        "video_encoder.rgb_encoder.weight",
        "video_encoder.rgb_encoder.bias",
        "video_decoder.weight",
        "video_decoder.bias",
    }
    assert summary["rgb_path_trainable_parameters"] == sum(
        parameter.numel()
        for parameter in model.video_encoder.rgb_encoder.parameters()
    )


def test_joint_diagnostic_unfreezes_both_geometry_decoders():
    model = _stub_model(train_geometry_decoders=True)
    summary = model.configure_decoder_only_diagnostic()

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert trainable_names == {
        "video_decoder.weight",
        "video_decoder.bias",
        "metric_decoder.weight",
        "metric_decoder.bias",
        "pointmap_decoder.weight",
        "pointmap_decoder.bias",
    }
    assert summary["metric_decoder_trainable_parameters"] == sum(
        parameter.numel() for parameter in model.metric_decoder.parameters()
    )
    assert summary["pointmap_decoder_trainable_parameters"] == sum(
        parameter.numel() for parameter in model.pointmap_decoder.parameters()
    )


def test_decoder_only_keeps_frozen_modules_in_eval_mode():
    model = _stub_model()
    model.configure_decoder_only_diagnostic()
    model.train()

    assert model.video_decoder.training
    assert not model.backbone.training
    assert not model.video_encoder.training
    assert not model.metric_encoder.training
    assert not model.metric_decoder.training
    assert not model.pointmap_decoder.training


def test_rgb_path_diagnostic_trains_only_rgb_encoder_child():
    model = _stub_model(train_rgb_path=True)
    model.configure_decoder_only_diagnostic()
    model.train()

    assert not model.video_encoder.training
    assert model.video_encoder.rgb_encoder.training
    assert not model.video_encoder.frozen.training
    assert model.video_decoder.training
    assert not model.backbone.training
    assert not model.metric_encoder.training
    assert not model.metric_decoder.training
    assert not model.pointmap_decoder.training


def test_joint_diagnostic_trains_only_selected_decoders():
    model = _stub_model(train_geometry_decoders=True)
    model.configure_decoder_only_diagnostic()
    model.train()

    assert not model.backbone.training
    assert not model.video_encoder.training
    assert not model.metric_encoder.training
    assert model.video_decoder.training
    assert model.metric_decoder.training
    assert model.pointmap_decoder.training


def test_rgb_path_diagnostic_backpropagates_through_frozen_latent_layers():
    model = _stub_model(train_rgb_path=True)
    model.config.decoder_only_sample_posterior = False
    model.backbone = nn.Identity()
    model.video_decoder = _ScaleDecoder()

    def encode_features(features, video_size, rgb_video, sample_posterior):
        del features, video_size, sample_posterior
        rgb_scale = model.video_encoder.rgb_encoder.weight.mean()
        mu = rgb_video * rgb_scale
        return mu, mu, torch.zeros_like(mu)

    model._encode_2d_features = encode_features
    model._video_objective = lambda reconstruction, target: {
        "video_quality_loss": (reconstruction - target).square().mean()
    }
    model.configure_decoder_only_diagnostic()
    model.train()
    video = torch.ones(1, 2, 1, 3, 4, 4)

    outputs = model._decoder_only_forward(video)
    outputs["loss"].backward()

    assert model.video_encoder.rgb_encoder.weight.grad is not None
    assert model.video_encoder.rgb_encoder.weight.grad.abs().sum() > 0
    assert model.video_decoder.scale.grad is not None
    assert model.video_decoder.scale.grad.abs() > 0
    assert model.video_encoder.frozen.weight.grad is None


def test_video_objective_backpropagates_to_reconstruction():
    model = _stub_model()
    model.config = SimpleNamespace(
        decoder_only_diagnostic=True,
        video_reconstruction_loss_weight=1.0,
        lpips_loss_weight=0.0,
        ssim_loss_weight=0.0,
        spatial_gradient_loss_weight=0.0,
        laplacian_loss_weight=0.0,
        temporal_difference_loss_weight=0.0,
    )
    reconstruction = torch.zeros(1, 2, 1, 3, 8, 8, requires_grad=True)
    target = torch.ones_like(reconstruction)

    losses = model._video_objective(reconstruction, target)
    losses["video_quality_loss"].backward()

    assert reconstruction.grad is not None
    assert torch.isfinite(reconstruction.grad).all()
    assert reconstruction.grad.abs().sum() > 0


def test_pointmap_visualization_runs_frozen_geometry_branch():
    class Backbone(nn.Module):
        def forward(self, video):
            return video

        @staticmethod
        def patch_aligned_image_size(image_size):
            return image_size

    class MetricEncoder(nn.Module):
        def forward(self, features, camera_k, base_from_camera, *args, **kwargs):
            del features, base_from_camera, args, kwargs
            return camera_k.new_ones((1, 2, 4)), None, None

    class MetricDecoder(nn.Module):
        def forward(self, tokens, output_time):
            grid = tokens.new_ones((1, output_time, 4, 2, 3))
            return tokens, grid

    class PointmapDecoder(nn.Module):
        def forward(self, grid, camera_k, base_from_camera):
            del grid, base_from_camera
            batch, time, views = camera_k.shape[:3]
            pointmap = camera_k.new_zeros((batch, time, views, 3, 2, 3))
            logits = camera_k.new_zeros((batch, time, views, 2, 3))
            return pointmap, logits, logits, logits.bool()

    model = _stub_model()
    model.backbone = Backbone()
    model.metric_encoder = MetricEncoder()
    model.metric_decoder = MetricDecoder()
    model.pointmap_decoder = PointmapDecoder()
    model._geometry_features = lambda features: features
    inputs = {
        "video": torch.zeros(1, 2, 1, 3, 4, 6, dtype=torch.uint8),
        "camera_K": torch.eye(3).reshape(1, 1, 1, 3, 3).expand(1, 2, 1, 3, 3),
        "T_b0_camera": torch.eye(4)
        .reshape(1, 1, 1, 4, 4)
        .expand(1, 2, 1, 4, 4),
    }

    outputs = model.pointmap_outputs_for_visualization(inputs)

    assert outputs["predicted_pointmap_b0"].shape == (1, 2, 1, 3, 2, 3)
    assert not outputs["predicted_pointmap_b0"].requires_grad
