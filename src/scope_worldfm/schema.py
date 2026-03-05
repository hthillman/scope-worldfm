"""Configuration schema for WorldFM novel view synthesis pipeline."""

from typing import ClassVar, Literal

from pydantic import Field

from scope.core.pipelines.artifacts import HuggingfaceRepoArtifact
from scope.core.pipelines.base_schema import (
    BasePipelineConfig,
    CtrlInput,
    ModeDefaults,
    ui_field_config,
)


class WorldFMConfig(BasePipelineConfig):
    """Real-time novel view synthesis from a single reference image."""

    pipeline_id: ClassVar[str] = "worldfm"
    pipeline_name: ClassVar[str] = "WorldFM"
    pipeline_description: ClassVar[str] = (
        "Real-time novel view synthesis from a single reference image using "
        "WorldFM. Generates a 3D point cloud from the input image, then "
        "renders photorealistic views at arbitrary camera poses. Navigate "
        "the scene with WASD keys and mouse, or use the slider controls."
    )

    supports_prompts: ClassVar[bool] = False
    supports_cache_management: ClassVar[bool] = True
    estimated_vram_gb: ClassVar[float | None] = 24.0

    # Text mode: generates from internal 3D state, not from video input.
    modes: ClassVar[dict[str, ModeDefaults]] = {
        "text": ModeDefaults(default=True),
    }

    artifacts: ClassVar[list] = [
        HuggingfaceRepoArtifact(
            repo_id="inspatio/worldfm",
            files=[
                "worldfm_1-step.pth",
                "worldfm_2-step.pth",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            ],
        ),
        HuggingfaceRepoArtifact(
            repo_id="Ruicheng/moge-2-vitl-normal",
            files=[
                "model.safetensors",
            ],
        ),
    ]

    # --- Controller input (WASD + mouse) ---
    ctrl_input: CtrlInput | None = None

    # ===== LOAD-TIME PARAMETERS (require pipeline reload) =====

    worldfm_repo_path: str = Field(
        default="",
        description=(
            "Optional. Path to a local clone of the WorldFM repo. "
            "Leave empty to auto-clone on first load (requires git). "
            "The repo is cached at ~/.daydream-scope/repos/worldfm."
        ),
        json_schema_extra=ui_field_config(
            order=-1,
            label="WorldFM Repo Path",
            is_load_param=True,
            category="configuration",
        ),
    )

    reference_image: str = Field(
        default="",
        description=(
            "Path to reference image for scene generation. This image will be "
            "expanded into a 360-degree panorama and 3D point cloud for novel "
            "view synthesis."
        ),
        json_schema_extra=ui_field_config(
            order=0,
            label="Reference Image",
            is_load_param=True,
            category="configuration",
        ),
    )

    model_variant: Literal["1-step", "2-step"] = Field(
        default="2-step",
        description=(
            "WorldFM inference variant. 2-step provides better results at "
            "moderate speed. 1-step is faster but lower quality."
        ),
        json_schema_extra=ui_field_config(
            order=1,
            label="Model Variant",
            is_load_param=True,
            category="configuration",
        ),
    )

    image_size: int = Field(
        default=512,
        ge=256,
        le=1024,
        description=(
            "Output image resolution. Higher values produce more detail but "
            "are slower and use more VRAM."
        ),
        json_schema_extra=ui_field_config(
            order=2,
            label="Image Size",
            is_load_param=True,
            category="configuration",
        ),
    )

    render_size: int = Field(
        default=512,
        ge=256,
        le=1024,
        description=(
            "Resolution for intermediate point cloud rendering. Should match "
            "or be close to image_size for best results."
        ),
        json_schema_extra=ui_field_config(
            order=3,
            label="Render Size",
            is_load_param=True,
            category="configuration",
        ),
    )

    # ===== RUNTIME PARAMETERS (adjustable during streaming) =====

    cfg_scale: float = Field(
        default=4.5,
        ge=0.0,
        le=15.0,
        description=(
            "Classifier-free guidance scale. Higher values produce sharper "
            "images but may introduce artifacts."
        ),
        json_schema_extra=ui_field_config(
            order=10,
            label="CFG Scale",
        ),
    )

    move_speed: float = Field(
        default=0.05,
        ge=0.001,
        le=0.5,
        description="Camera translation speed when using WASD keys.",
        json_schema_extra=ui_field_config(
            order=20,
            label="Move Speed",
        ),
    )

    look_sensitivity: float = Field(
        default=0.003,
        ge=0.0005,
        le=0.02,
        description="Mouse look sensitivity for camera rotation.",
        json_schema_extra=ui_field_config(
            order=21,
            label="Look Sensitivity",
        ),
    )

    vertical_speed: float = Field(
        default=0.05,
        ge=0.001,
        le=0.5,
        description="Camera vertical movement speed (Space = up, Shift = down).",
        json_schema_extra=ui_field_config(
            order=22,
            label="Vertical Speed",
        ),
    )

    yaw_offset: float = Field(
        default=0.0,
        ge=-180.0,
        le=180.0,
        description=(
            "Manual yaw offset in degrees. Adds to controller-driven rotation."
        ),
        json_schema_extra=ui_field_config(
            order=30,
            label="Yaw Offset",
        ),
    )

    pitch_offset: float = Field(
        default=0.0,
        ge=-90.0,
        le=90.0,
        description=(
            "Manual pitch offset in degrees. Negative = look down, positive = look up."
        ),
        json_schema_extra=ui_field_config(
            order=31,
            label="Pitch Offset",
        ),
    )

    distance_offset: float = Field(
        default=0.0,
        ge=-5.0,
        le=5.0,
        description="Manual camera distance offset from the scene origin.",
        json_schema_extra=ui_field_config(
            order=32,
            label="Distance Offset",
        ),
    )

    use_multistep: bool = Field(
        default=False,
        description=(
            "Use multi-step DPM solver instead of the default 1/2-step mode. "
            "Slower but produces higher quality results."
        ),
        json_schema_extra=ui_field_config(
            order=40,
            label="Multi-step Mode",
        ),
    )

    multistep_count: int = Field(
        default=14,
        ge=4,
        le=50,
        description="Number of diffusion steps when multi-step mode is enabled.",
        json_schema_extra=ui_field_config(
            order=41,
            label="Multi-step Count",
        ),
    )
