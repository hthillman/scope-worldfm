"""WorldFM novel view synthesis pipeline for Daydream Scope.

Generates photorealistic novel views from a single reference image using
WorldFM's 4-stage pipeline:

1. Panorama generation  (one-time, in __init__)
2. Depth estimation + point cloud  (one-time, in __init__)
3. Point cloud rendering at camera pose  (per-frame)
4. Diffusion synthesis  (per-frame)

Camera is controlled via WASD/mouse (CtrlInput) and/or slider parameters.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from scope.core.config import get_model_file_path
from scope.core.pipelines.controller import CtrlInput
from scope.core.pipelines.interface import Pipeline

from .camera import CameraState
from .schema import WorldFMConfig

if TYPE_CHECKING:
    from scope.core.pipelines.base_schema import BasePipelineConfig

logger = logging.getLogger(__name__)

_DEFAULT_REPO_DIR = Path.home() / ".daydream-scope" / "repos" / "worldfm"


class WorldFMPipeline(Pipeline):
    """Real-time novel view synthesis using WorldFM."""

    @classmethod
    def get_config_class(cls) -> type[BasePipelineConfig]:
        return WorldFMConfig

    def __init__(self, device: torch.device | None = None, **kwargs):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Read load-time parameters
        worldfm_repo_path = kwargs.get("worldfm_repo_path", "")
        reference_image = kwargs.get("reference_image", "")
        model_variant = kwargs.get("model_variant", "2-step")
        image_size = kwargs.get("image_size", 512)
        render_size = kwargs.get("render_size", 512)

        self._image_size = image_size
        self._render_size = render_size
        self._step = 1 if model_variant == "1-step" else 2

        # Ensure WorldFM repo is available (auto-clone on first use)
        repo_dir = self._ensure_worldfm_repo(worldfm_repo_path)

        # Bootstrap WorldFM imports via sys.path (repo is not pip-installable)
        self._setup_worldfm_paths(str(repo_dir))

        # Camera state persists across frames
        self._camera = CameraState(image_size=image_size)
        self._last_cond_idx: int | None = None

        # Resolve model paths — try Scope's artifact dir first, fall back
        # to the weights/ directory inside the WorldFM repo clone.
        worldfm_model_path = self._resolve_model_path(
            f"inspatio/worldfm/worldfm_{self._step}-step.pth",
            fallback=repo_dir / "weights" / f"worldfm_{self._step}-step.pth",
        )
        worldfm_vae_path = self._resolve_model_path(
            "inspatio/worldfm/vae",
            fallback=repo_dir / "weights" / "vae",
        )
        moge_path = self._resolve_model_path(
            "Ruicheng/moge-2-vitl-normal",
            fallback=None,
        )

        # --- Run one-time scene setup (Steps 1-3) ---
        logger.info("WorldFM: Starting scene setup from reference image...")

        # Step 1: Generate panorama from reference image
        self._panorama_rgb = self._run_panorama_generation(reference_image)

        # Step 2: Depth estimation + point cloud
        self._pp_result = self._run_depth_estimation(
            self._panorama_rgb, moge_path
        )

        # Step 3: Initialize point cloud renderer + condition database
        self._renderer, self._cond_db = self._init_renderer(
            self._pp_result, render_size
        )

        # Step 4: Initialize WorldFM diffusion model
        self._service = self._init_worldfm(
            model_path=str(worldfm_model_path),
            vae_path=str(worldfm_vae_path),
            image_size=image_size,
            step=self._step,
        )

        # Set initial condition image
        if hasattr(self._pp_result, "condition_images") and self._pp_result.condition_images:
            self._service.set_cond2_from_array(
                self._pp_result.condition_images[0]
            )
            self._last_cond_idx = 0

        logger.info("WorldFM: Scene setup complete, ready for streaming")

    def __call__(self, **kwargs) -> dict:
        """Generate a novel view at the current camera pose.

        Called once per frame during streaming.
        """
        t0 = time.perf_counter()

        # --- Read runtime parameters from kwargs ---
        ctrl_input: CtrlInput = kwargs.get("ctrl_input") or CtrlInput()
        cfg_scale = kwargs.get("cfg_scale", 4.5)
        move_speed = kwargs.get("move_speed", 0.05)
        look_sensitivity = kwargs.get("look_sensitivity", 0.003)
        vertical_speed = kwargs.get("vertical_speed", 0.05)
        yaw_offset = kwargs.get("yaw_offset", 0.0)
        pitch_offset = kwargs.get("pitch_offset", 0.0)
        distance_offset = kwargs.get("distance_offset", 0.0)
        use_multistep = kwargs.get("use_multistep", False)
        multistep_count = kwargs.get("multistep_count", 14)

        # Handle cache management (reset camera to origin)
        manage_cache = kwargs.get("manage_cache", False)
        init_cache = kwargs.get("init_cache", False)
        if manage_cache or init_cache:
            self._camera.reset()
            self._last_cond_idx = None

        # --- Update camera from controller input ---
        self._camera.update_from_controller(
            ctrl_input,
            move_speed=move_speed,
            look_sensitivity=look_sensitivity,
            vertical_speed=vertical_speed,
        )

        # --- Compute camera matrices ---
        c2w = self._camera.get_c2w(
            yaw_offset_deg=yaw_offset,
            pitch_offset_deg=pitch_offset,
            distance_offset=distance_offset,
        )
        K = self._camera.get_K()

        # --- Step 3: Render point cloud at current pose ---
        render_rgb_u8, cond_idx = self._render_at_pose(K, c2w)

        # Update condition image if the best match changed
        if cond_idx is not None and cond_idx != self._last_cond_idx:
            if hasattr(self._pp_result, "condition_images"):
                self._service.set_cond2_from_array(
                    self._pp_result.condition_images[cond_idx]
                )
                self._last_cond_idx = cond_idx

        # --- Step 4: Diffusion synthesis ---
        if use_multistep:
            output = self._service.infer_from_render_u8_multistep(
                render_rgb_u8,
                sample_steps=multistep_count,
                cfg_scale=cfg_scale,
            )
        else:
            output = self._service.infer_from_render_u8(render_rgb_u8)

        # --- Convert to Scope output format ---
        # WorldFM output shape varies; normalize to THWC [0,1]
        output = self._to_scope_format(output)

        elapsed = time.perf_counter() - t0
        logger.debug(
            "WorldFM frame: %.3fs (%.1f FPS)",
            elapsed,
            1.0 / max(elapsed, 1e-6),
        )

        return {"video": output}

    # ------------------------------------------------------------------
    # Private: path setup
    # ------------------------------------------------------------------

    @staticmethod
    def _ensure_worldfm_repo(repo_path: str) -> Path:
        """Ensure the WorldFM repo is available, auto-cloning if needed.

        If *repo_path* is provided, it is used directly.  Otherwise the
        repo is automatically cloned (with submodules) to a standard
        location under ``~/.daydream-scope/repos/worldfm`` on first use.
        Subsequent loads reuse the cached clone.
        """
        if repo_path:
            resolved = Path(repo_path).expanduser().resolve()
            if not resolved.is_dir():
                raise ValueError(
                    f"WorldFM repo path does not exist: '{repo_path}'"
                )
            return resolved

        # Check for cached clone
        if (
            _DEFAULT_REPO_DIR.is_dir()
            and (_DEFAULT_REPO_DIR / "modules").is_dir()
        ):
            logger.info(
                "Using cached WorldFM repo at %s", _DEFAULT_REPO_DIR
            )
            return _DEFAULT_REPO_DIR

        # Auto-clone
        logger.info(
            "Cloning WorldFM repo (first-time setup, may take a few "
            "minutes)..."
        )
        _DEFAULT_REPO_DIR.parent.mkdir(parents=True, exist_ok=True)

        try:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--recursive",
                    "https://github.com/inspatio/worldfm.git",
                    str(_DEFAULT_REPO_DIR),
                ],
                check=True,
                timeout=600,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "git is required to auto-clone the WorldFM repo. "
                "Install git, or manually clone the repo and set the "
                "'WorldFM Repo Path' parameter."
            ) from None
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                "WorldFM repo clone timed out after 10 minutes."
            ) from None
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"Failed to clone WorldFM repo: {exc}"
            ) from exc

        logger.info("WorldFM repo cloned to %s", _DEFAULT_REPO_DIR)
        return _DEFAULT_REPO_DIR

    @staticmethod
    def _setup_worldfm_paths(repo_path: str) -> None:
        """Add WorldFM repo and submodule directories to sys.path.

        This mirrors the ``setup_external_repos()`` function in WorldFM's
        own ``run_pipeline.py``.  It must be called before any
        ``from modules.*`` or ``from worldfm.*`` imports.
        """
        repo = Path(repo_path).expanduser().resolve()

        if not repo.is_dir():
            raise ValueError(
                f"WorldFM repo path does not exist: '{repo_path}'. "
                "Clone the repo with: "
                "git clone --recursive https://github.com/inspatio/worldfm.git"
            )

        # Verify expected directories
        for subdir in ("modules", "worldfm"):
            if not (repo / subdir).is_dir():
                raise ValueError(
                    f"'{repo}' does not look like a WorldFM repo "
                    f"(missing {subdir}/ directory)."
                )

        # Add repo root so `from modules.*` and `from worldfm.*` resolve
        repo_str = str(repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
            logger.info("Added WorldFM repo to sys.path: %s", repo_str)

        # Add submodule paths (order matters: MoGe must be first because
        # HunyuanWorld internally imports moge)
        submodule_dirs = [
            repo / "submodules" / "MoGe",
            repo / "submodules" / "HunyuanWorld-1.0",
            repo / "submodules" / "Real-ESRGAN",
            repo / "submodules" / "ZIM",
        ]
        for sub in submodule_dirs:
            sub_str = str(sub)
            if sub.is_dir() and sub_str not in sys.path:
                sys.path.insert(0, sub_str)
                logger.debug("Added submodule to sys.path: %s", sub_str)

    @staticmethod
    def _resolve_model_path(
        scope_relative: str,
        fallback: Path | None,
    ) -> Path:
        """Try Scope's artifact directory first, fall back to local path."""
        scope_path = get_model_file_path(scope_relative)
        if scope_path.exists():
            return scope_path
        if fallback is not None and fallback.exists():
            logger.info(
                "Using local model path (not in Scope artifacts): %s",
                fallback,
            )
            return fallback
        return scope_path  # Return Scope path even if missing; let caller error

    # ------------------------------------------------------------------
    # Private: one-time setup methods
    # ------------------------------------------------------------------

    def _run_panorama_generation(self, reference_image: str) -> np.ndarray:
        """Step 1: Generate 360-degree panorama from reference image.

        The panorama model is freed after use to reclaim VRAM.
        """
        from modules.panogen import Image2PanoramaDemo

        if not reference_image or not Path(reference_image).exists():
            raise ValueError(
                f"Reference image not found: '{reference_image}'. "
                "Set a valid image path in the 'Reference Image' parameter."
            )

        logger.info("Step 1/4: Generating panorama from %s", reference_image)

        panogen = Image2PanoramaDemo(args=None)
        panorama = panogen.run(
            prompt="",
            negative_prompt="",
            image_path=reference_image,
            seed=42,
            save_to_disk=False,
        )

        # Convert PIL to numpy RGB
        panorama_rgb = np.array(panorama)

        # Free panorama model VRAM
        del panogen
        torch.cuda.empty_cache()

        logger.info("Step 1/4 complete: panorama generated")
        return panorama_rgb

    def _run_depth_estimation(
        self, panorama_rgb: np.ndarray, moge_path: Path
    ) -> object:
        """Step 2: Depth estimation and point cloud generation.

        MoGe model is freed after use to reclaim VRAM.
        """
        logger.info("Step 2/4: Running depth estimation")

        from moge.model import MoGeModel

        moge = MoGeModel.from_pretrained(str(moge_path))
        moge = moge.to(self.device).eval()

        # WorldFM expects BGR for processing
        panorama_bgr = panorama_rgb[:, :, ::-1].copy()

        # Run MoGe depth estimation on panorama views
        from modules.moge_pano import get_panorama_cameras, merge_panorama_depth

        cameras = get_panorama_cameras(n_views=42, fov=45.0)
        depth_raw = merge_panorama_depth(
            panorama_bgr,
            moge,
            cameras,
            max_width=4096,
            max_height=2048,
            batch_size=4,
        )

        # Free MoGe VRAM
        del moge
        torch.cuda.empty_cache()

        # Post-process: create point cloud + condition images
        from modules.pano_postprocess import postprocess_panorama

        result = postprocess_panorama(panorama_bgr, depth_raw)

        logger.info("Step 2/4 complete: point cloud generated")
        return result

    def _init_renderer(
        self, pp_result: object, render_size: int
    ) -> tuple[object, object]:
        """Step 3: Initialize point cloud renderer and condition database."""
        logger.info("Step 3/4: Initializing point cloud renderer")

        from modules.depth_selector import build_condition_db_in_memory
        from modules.point_renderer import TorchPointCloudRenderer

        renderer = TorchPointCloudRenderer(
            points_xyz=pp_result.ply_xyz,
            points_rgb=(pp_result.ply_rgb / 255.0).astype(np.float32),
            width=render_size,
            height=render_size,
            device=str(self.device),
        )

        cond_db = build_condition_db_in_memory(
            condition_images=pp_result.condition_images,
            transforms=pp_result.transforms,
            renderer=renderer,
        )

        logger.info("Step 3/4 complete: renderer ready")
        return renderer, cond_db

    def _init_worldfm(
        self,
        model_path: str,
        vae_path: str,
        image_size: int,
        step: int,
    ) -> object:
        """Step 4: Load WorldFM diffusion model."""
        logger.info("Step 4/4: Loading WorldFM diffusion model")

        from modules.worldfm_infer import (
            WorldFMInprocessConfig,
            WorldFMTriConditionInprocess,
        )

        config = WorldFMInprocessConfig(
            model_path=model_path,
            vae_path=vae_path,
            image_size=image_size,
            step=step,
            cfg_scale=0.0,
            device=str(self.device),
            weight_dtype=torch.float16,
            version="sigma",
        )

        service = WorldFMTriConditionInprocess(config)

        logger.info("Step 4/4 complete: WorldFM loaded")
        return service

    # ------------------------------------------------------------------
    # Private: per-frame methods
    # ------------------------------------------------------------------

    def _render_at_pose(
        self, K: np.ndarray, c2w: np.ndarray
    ) -> tuple[torch.Tensor, int | None]:
        """Render point cloud at the given camera pose.

        Returns the rendered RGB tensor (uint8) and the index of the
        best-matching condition image.
        """
        render_result = self._renderer.render_torch(
            K_3x3=K,
            c2w_4x4=c2w,
            c2w_is_camera_to_world=True,
        )
        render_rgb_u8 = render_result.rgb

        # Select best condition image for this viewpoint
        cond_idx = None
        try:
            from modules.depth_selector import select_best_condition_index

            cond_idx = select_best_condition_index(
                render_depth=render_result.depth,
                K=K,
                c2w=c2w,
                cond_db=self._cond_db,
            )
        except Exception:
            logger.debug("Condition selection failed, keeping current", exc_info=True)

        return render_rgb_u8, cond_idx

    @staticmethod
    def _to_scope_format(output: torch.Tensor) -> torch.Tensor:
        """Convert WorldFM output to Scope's THWC [0,1] format.

        WorldFM typically outputs (1, 3, H, W) or (3, H, W) in [-1, 1].
        Scope expects (T, H, W, C) float32 in [0, 1].
        """
        if output.dim() == 3:
            # (3, H, W) -> (1, 3, H, W)
            output = output.unsqueeze(0)

        if output.dim() == 4 and output.shape[1] == 3:
            # NCHW -> NHWC
            output = output.permute(0, 2, 3, 1)

        # [-1, 1] -> [0, 1]
        if output.min() < 0:
            output = (output + 1.0) / 2.0

        return output.float().clamp(0, 1)
