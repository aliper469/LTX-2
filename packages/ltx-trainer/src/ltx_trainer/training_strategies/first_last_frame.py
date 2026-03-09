"""First-and-last-frame conditioning training strategy.

This strategy extends text-to-video training by conditioning on both the first
and last frames simultaneously. The model receives clean (un-noised) tokens for
the first and last frame, and learns to generate the intermediate frames.

Use cases:
- Keyframe interpolation: generate the in-between frames given start and end frames
- Controlled generation with a known beginning and ending
- Training models for video completion tasks
"""

from typing import Any, Literal

import torch
from pydantic import Field
from torch import Tensor

from ltx_core.model.transformer.modality import Modality
from ltx_trainer import logger
from ltx_trainer.timestep_samplers import TimestepSampler
from ltx_trainer.training_strategies.base_strategy import (
    DEFAULT_FPS,
    ModelInputs,
    TrainingStrategy,
    TrainingStrategyConfigBase,
)


class FirstLastFrameConfig(TrainingStrategyConfigBase):
    """Configuration for first-and-last-frame conditioning training strategy."""

    name: Literal["first_last_frame"] = "first_last_frame"

    first_frame_conditioning_p: float = Field(
        default=0.9,
        description=(
            "Probability of conditioning on the first frame during training. "
            "When triggered, the first frame tokens are kept clean (un-noised)."
        ),
        ge=0.0,
        le=1.0,
    )

    last_frame_conditioning_p: float = Field(
        default=0.9,
        description=(
            "Probability of conditioning on the last frame during training. "
            "When triggered, the last frame tokens are kept clean (un-noised). "
            "Applied independently of first_frame_conditioning_p."
        ),
        ge=0.0,
        le=1.0,
    )

    with_audio: bool = Field(
        default=False,
        description="Whether to include audio in training (joint audio-video generation)",
    )

    audio_latents_dir: str = Field(
        default="audio_latents",
        description="Directory name for audio latents when with_audio is True",
    )


class FirstLastFrameStrategy(TrainingStrategy):
    """First-and-last-frame conditioning training strategy.

    Conditions the model on both the first and last frame of a video clip,
    training it to generate the intermediate content. Each frame's conditioning
    is applied independently with its own probability, allowing the model to
    also learn single-frame-conditioned generation as a special case.
    """

    config: FirstLastFrameConfig

    def __init__(self, config: FirstLastFrameConfig):
        super().__init__(config)

    @property
    def requires_audio(self) -> bool:
        return self.config.with_audio

    def get_data_sources(self) -> dict[str, str]:
        sources = {
            "latents": "latents",
            "conditions": "conditions",
        }
        if self.config.with_audio:
            sources[self.config.audio_latents_dir] = "audio_latents"
        return sources

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        timestep_sampler: TimestepSampler,
    ) -> ModelInputs:
        """Prepare inputs for first-and-last-frame conditioning training."""
        latents = batch["latents"]
        video_latents = latents["latents"]

        num_frames = latents["num_frames"][0].item()
        height = latents["height"][0].item()
        width = latents["width"][0].item()

        # Patchify: [B, C, F, H, W] -> [B, seq_len, C]
        video_latents = self._video_patchifier.patchify(video_latents)

        fps = latents.get("fps", None)
        if fps is not None and not torch.all(fps == fps[0]):
            logger.warning(
                f"Different FPS values found in the batch. Found: {fps.tolist()}, "
                f"using the first one: {fps[0].item()}"
            )
        fps = fps[0].item() if fps is not None else DEFAULT_FPS

        conditions = batch["conditions"]
        video_prompt_embeds = conditions["video_prompt_embeds"]
        audio_prompt_embeds = conditions["audio_prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]

        batch_size = video_latents.shape[0]
        video_seq_len = video_latents.shape[1]
        device = video_latents.device
        dtype = video_latents.dtype

        # Build conditioning mask covering first frame, last frame, or both
        video_conditioning_mask = self._create_first_last_frame_conditioning_mask(
            batch_size=batch_size,
            sequence_length=video_seq_len,
            height=height,
            width=width,
            device=device,
            first_frame_conditioning_p=self.config.first_frame_conditioning_p,
            last_frame_conditioning_p=self.config.last_frame_conditioning_p,
        )

        # Sample noise and sigmas
        sigmas = timestep_sampler.sample_for(video_latents)
        video_noise = torch.randn_like(video_latents)

        # Apply noise: noisy = (1 - sigma) * clean + sigma * noise
        sigmas_expanded = sigmas.view(-1, 1, 1)
        noisy_video = (1 - sigmas_expanded) * video_latents + sigmas_expanded * video_noise

        # Conditioning tokens stay clean
        conditioning_mask_expanded = video_conditioning_mask.unsqueeze(-1)
        noisy_video = torch.where(conditioning_mask_expanded, video_latents, noisy_video)

        # Velocity-prediction targets
        video_targets = video_noise - video_latents

        # Per-token timesteps: 0 for conditioning tokens, sigma for the rest
        video_timesteps = self._create_per_token_timesteps(video_conditioning_mask, sigmas.squeeze())

        video_positions = self._get_video_positions(
            num_frames=num_frames,
            height=height,
            width=width,
            batch_size=batch_size,
            fps=fps,
            device=device,
            dtype=dtype,
        )

        video_modality = Modality(
            enabled=True,
            sigma=sigmas,
            latent=noisy_video,
            timesteps=video_timesteps,
            positions=video_positions,
            context=video_prompt_embeds,
            context_mask=prompt_attention_mask,
        )

        # Loss only on non-conditioning tokens
        video_loss_mask = ~video_conditioning_mask

        audio_modality = None
        audio_targets = None
        audio_loss_mask = None

        if self.config.with_audio:
            audio_modality, audio_targets, audio_loss_mask = self._prepare_audio_inputs(
                batch=batch,
                sigmas=sigmas,
                audio_prompt_embeds=audio_prompt_embeds,
                prompt_attention_mask=prompt_attention_mask,
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )

        return ModelInputs(
            video=video_modality,
            audio=audio_modality,
            video_targets=video_targets,
            audio_targets=audio_targets,
            video_loss_mask=video_loss_mask,
            audio_loss_mask=audio_loss_mask,
        )

    def _prepare_audio_inputs(
        self,
        batch: dict[str, Any],
        sigmas: Tensor,
        audio_prompt_embeds: Tensor,
        prompt_attention_mask: Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Modality, Tensor, Tensor]:
        """Prepare audio inputs for joint audio-video training."""
        audio_data = batch["audio_latents"]
        audio_latents = audio_data["latents"]
        audio_latents = self._audio_patchifier.patchify(audio_latents)

        audio_seq_len = audio_latents.shape[1]
        audio_noise = torch.randn_like(audio_latents)

        sigmas_expanded = sigmas.view(-1, 1, 1)
        noisy_audio = (1 - sigmas_expanded) * audio_latents + sigmas_expanded * audio_noise
        audio_targets = audio_noise - audio_latents

        audio_timesteps = sigmas.view(-1, 1).expand(-1, audio_seq_len)

        audio_positions = self._get_audio_positions(
            num_time_steps=audio_seq_len,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

        audio_modality = Modality(
            enabled=True,
            latent=noisy_audio,
            sigma=sigmas,
            timesteps=audio_timesteps,
            positions=audio_positions,
            context=audio_prompt_embeds,
            context_mask=prompt_attention_mask,
        )

        audio_loss_mask = torch.ones(batch_size, audio_seq_len, dtype=torch.bool, device=device)
        return audio_modality, audio_targets, audio_loss_mask

    def compute_loss(
        self,
        video_pred: Tensor,
        audio_pred: Tensor | None,
        inputs: ModelInputs,
    ) -> Tensor:
        """Compute masked MSE loss on non-conditioning tokens."""
        video_loss = (video_pred - inputs.video_targets).pow(2)
        video_loss_mask = inputs.video_loss_mask.unsqueeze(-1).float()
        video_loss = video_loss.mul(video_loss_mask).div(video_loss_mask.mean())
        video_loss = video_loss.mean()

        if not self.config.with_audio or audio_pred is None or inputs.audio_targets is None:
            return video_loss

        audio_loss = (audio_pred - inputs.audio_targets).pow(2).mean()
        return video_loss + audio_loss

    @staticmethod
    def _create_first_last_frame_conditioning_mask(
        batch_size: int,
        sequence_length: int,
        height: int,
        width: int,
        device: torch.device,
        first_frame_conditioning_p: float = 0.9,
        last_frame_conditioning_p: float = 0.9,
    ) -> Tensor:
        """Create a conditioning mask that can cover the first frame, last frame, or both.

        Args:
            batch_size: Batch size.
            sequence_length: Total patchified sequence length.
            height: Latent height (in patches).
            width: Latent width (in patches).
            device: Target device.
            first_frame_conditioning_p: Probability of marking the first frame as conditioning.
            last_frame_conditioning_p: Probability of marking the last frame as conditioning.

        Returns:
            Boolean mask [B, seq_len] where True = conditioning token (kept clean, timestep=0).
        """
        conditioning_mask = torch.zeros(batch_size, sequence_length, dtype=torch.bool, device=device)

        frame_tokens = height * width

        # Sample first-frame conditioning independently for each item in the batch.
        if first_frame_conditioning_p > 0:
            first_frame_mask = torch.rand(batch_size, device=device) < first_frame_conditioning_p
            first_end = frame_tokens
            if first_end <= sequence_length:
                conditioning_mask[first_frame_mask, :first_end] = True

        # Sample last-frame conditioning independently for each item in the batch.
        if last_frame_conditioning_p > 0:
            last_frame_mask = torch.rand(batch_size, device=device) < last_frame_conditioning_p
            last_start = sequence_length - frame_tokens
            if last_start >= 0:
                conditioning_mask[last_frame_mask, last_start:] = True

        return conditioning_mask

