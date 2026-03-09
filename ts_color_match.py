import importlib
import importlib.util
import os
import shutil
import subprocess
import tempfile
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import folder_paths


WINDOW_SIZE = 8
ENCODER_NAME = "resnet34"
DEFAULT_RESIDUAL_SCALE = 0.10


class ResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.net = smp.Unet(
            encoder_name=ENCODER_NAME,
            encoder_weights=None,
            in_channels=3,
            classes=3,
            activation=None,
        )

    def forward(
        self,
        x: torch.Tensor,
        strength: float = 1.0,
        residual_scale: float = DEFAULT_RESIDUAL_SCALE,
    ):
        residual = torch.tanh(self.net(x)) * float(residual_scale) * float(strength)
        pred = torch.clamp(x + residual, 0.0, 1.0)
        return pred, residual




def patch_basicsr_torchvision_import():
    old_text = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
    new_text = "from torchvision.transforms.functional import rgb_to_grayscale"

    for base in map(Path, sys.path):
        degradations_path = base / "basicsr" / "data" / "degradations.py"
        if degradations_path.exists():
            text = degradations_path.read_text(encoding="utf-8")
            if old_text in text:
                degradations_path.write_text(text.replace(old_text, new_text), encoding="utf-8")
            break


class TSColorMatchSequentialBias:

    EPS = 1e-6

    FPS = 30
    HEAD_WIN = 1
    TAIL_WIN = 1
    SAVE_TEMP_CHUNKS = True
    DEBUG = False

    DENOISE_MODEL_NAME = "005_colorDN_DFWB_s128w8_SwinIR-M_noise15.pth"
    DENOISE_BATCH_SIZE = 1
    DENOISE_STRENGTH = 1

    CCSR_MODEL_NAME = "real-world_ccsr-fp32.safetensors"
    CCSR_RESIZE_METHOD = "bicubic"
    CCSR_PRE_UPSCALE = 2.0
    CCSR_STEPS = 45
    CCSR_T_MAX = 0.16
    CCSR_T_MIN = 0.08
    CCSR_SAMPLING_METHOD = "ccsr"
    CCSR_TILE_SIZE = 512
    CCSR_TILE_STRIDE = 256
    CCSR_VAE_TILE_SIZE_ENCODE = 1024
    CCSR_VAE_TILE_SIZE_DECODE = 1024
    CCSR_COLOR_FIX_TYPE = "adain"
    CCSR_KEEP_MODEL_LOADED = False
    CCSR_SEED = 123

    LOW_QUALITY_MODEL_NAME = "low.pt"
    LOW_QUALITY_STRENGTH = 0.5
    LOW_QUALITY_RESIDUAL_SCALE = 0.10

    DOWNGRADE_MODE = "soft"
    DOWNGRADE_TARGET_FPS = 30

    def __init__(self):
        self._denoise_model = None
        self._denoise_model_name = None
        self._ccsr_model = None
        self._ccsr_model_name = None
        self._ccsr_nodes_module = None
        self._low_quality_model = None
        self._low_quality_model_name = None
        self._low_quality_meta: dict[str, Any] | None = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "chunk_size": ("INT", {"default": 81, "min": 1, "max": 99999, "step": 1}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "process"
    CATEGORY = "TS_Nodes/Video"

    @staticmethod
    def _rgb01_to_bgr8(rgb01: np.ndarray) -> np.ndarray:
        out = np.clip(rgb01 * 255.0, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _bgr8_to_rgb01(bgr8: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb

    @staticmethod
    def _sample_rgb01_all_pixels_from_bgr8(frame_bgr8: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr8, (480, 270), interpolation=cv2.INTER_AREA)
        rgb01 = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return rgb01.reshape(-1, 3)

    @staticmethod
    def _resize_rgb01(frame_rgb01: np.ndarray, width: int, height: int, interpolation: str = "bicubic") -> np.ndarray:
        interp_map = {
            "nearest": cv2.INTER_NEAREST,
            "nearest-exact": cv2.INTER_NEAREST,
            "bilinear": cv2.INTER_LINEAR,
            "bicubic": cv2.INTER_CUBIC,
            "area": cv2.INTER_AREA,
            "lanczos": cv2.INTER_LANCZOS4,
        }
        resized = cv2.resize(frame_rgb01.astype(np.float32), (int(width), int(height)), interpolation=interp_map.get(interpolation, cv2.INTER_CUBIC))
        return np.clip(resized, 0.0, 1.0).astype(np.float32)

    def _compute_stats(self, frames_bgr8: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        pxs = [self._sample_rgb01_all_pixels_from_bgr8(fr) for fr in frames_bgr8]
        px = np.concatenate(pxs, axis=0)
        mean = px.mean(axis=0).astype(np.float32)
        std = px.std(axis=0).astype(np.float32)
        return mean, std

    def _apply_color_transfer_rgb01(
        self,
        frame_bgr8: np.ndarray,
        target_mean: np.ndarray,
        target_std: np.ndarray,
        source_mean: np.ndarray,
        source_std: np.ndarray,
    ) -> np.ndarray:
        rgb01 = self._bgr8_to_rgb01(frame_bgr8)
        scale = target_std / (source_std + self.EPS)
        out = (rgb01 - source_mean) * scale + target_mean
        return np.clip(out, 0.0, 1.0)

    @staticmethod
    def _ensure_mp4v_writer(path: str, fps: int, w: int, h: int) -> cv2.VideoWriter:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(path, fourcc, float(fps), (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"Can't open VideoWriter for: {path}")
        return vw

    @staticmethod
    def _pad_tensor(x: torch.Tensor):
        _, _, h, w = x.size()
        pad_h = (WINDOW_SIZE - h % WINDOW_SIZE) % WINDOW_SIZE
        pad_w = (WINDOW_SIZE - w % WINDOW_SIZE) % WINDOW_SIZE
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x, h, w

    def _load_denoise_model(self, model_name: str | None = None):
        model_name = model_name or self.DENOISE_MODEL_NAME

        if self._denoise_model is not None and self._denoise_model_name == model_name:
            return self._denoise_model

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for denoised processing.")

        model_path = folder_paths.get_full_path("upscale_models", model_name)
        if model_path is None:
            raise FileNotFoundError(f"Model not found in upscale_models: {model_name}")

        patch_basicsr_torchvision_import()
        from basicsr.archs.swinir_arch import SwinIR

        model = SwinIR(
            upscale=1,
            in_chans=3,
            img_size=128,
            window_size=8,
            img_range=1.0,
            depths=[6, 6, 6, 6, 6, 6],
            embed_dim=180,
            num_heads=[6, 6, 6, 6, 6, 6],
            mlp_ratio=2,
            upsampler="",
            resi_connection="1conv",
        )

        state = torch.load(model_path, map_location="cpu")
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]
        elif "state_dict" in state:
            state = state["state_dict"]

        model.load_state_dict(state, strict=True)
        model.eval()
        model.to("cuda")

        self._denoise_model = model
        self._denoise_model_name = model_name
        return model

    def _find_ccsr_root(self) -> Path:
        here = Path(__file__).resolve().parent
        search_roots = [here.parent, here, Path.cwd()]
        seen = set()
        for root in search_roots:
            try:
                for child in root.iterdir():
                    if not child.is_dir():
                        continue
                    key = str(child.resolve())
                    if key in seen:
                        continue
                    seen.add(key)
                    name = child.name.lower()
                    if name.startswith("comfyui-ccsr") and (child / "__init__.py").exists() and (child / "nodes.py").exists():
                        return child
            except Exception:
                pass
        raise FileNotFoundError("ComfyUI-CCSR package not found рядом с WanVideoWrapper. Установи/положи папку ComfyUI-CCSR в custom_nodes.")

    def _load_ccsr_nodes_module(self):
        if self._ccsr_nodes_module is not None:
            return self._ccsr_nodes_module

        ccsr_root = self._find_ccsr_root()
        package_name = "ts_vendor_ccsr"
        if package_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                package_name,
                ccsr_root / "__init__.py",
                submodule_search_locations=[str(ccsr_root)],
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Не удалось создать spec для CCSR из {ccsr_root}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[package_name] = module
            spec.loader.exec_module(module)
        nodes_module = importlib.import_module(f"{package_name}.nodes")
        self._ccsr_nodes_module = nodes_module
        return nodes_module

    def _load_ccsr_model(self, model_name: str | None = None):
        model_name = model_name or self.CCSR_MODEL_NAME
        if self._ccsr_model is not None and self._ccsr_model_name == model_name:
            return self._ccsr_model

        nodes_module = self._load_ccsr_nodes_module()
        last_error = None

        try:
            selector = nodes_module.CCSR_Model_Select()
            ccsr_model = selector.load_ccsr_checkpoint(model_name)[0]
            self._ccsr_model = ccsr_model
            self._ccsr_model_name = model_name
            return ccsr_model
        except Exception as e:
            last_error = e

        try:
            downloader = nodes_module.DownloadAndLoadCCSRModel()
            ccsr_model = downloader.loadmodel(model_name)[0]
            self._ccsr_model = ccsr_model
            self._ccsr_model_name = model_name
            return ccsr_model
        except Exception as e:
            raise RuntimeError(
                f"Не удалось загрузить CCSR модель '{model_name}'. Либо положи её в checkpoints, либо установи ComfyUI-CCSR корректно. Последняя ошибка: {e}; первая ошибка: {last_error}"
            ) from e

    def _load_checkpoint_file(self, model_path: str, device: torch.device):
        ext = os.path.splitext(model_path)[1].lower()
        if ext == ".safetensors":
            try:
                from safetensors.torch import load_file
            except Exception as e:
                raise RuntimeError("To load .safetensors install safetensors: pip install safetensors") from e
            ckpt = load_file(model_path, device=str(device))
        else:
            ckpt = torch.load(model_path, map_location=device)
        return ckpt

    @staticmethod
    def _extract_state_dict(ckpt):
        if isinstance(ckpt, dict):
            if "model_state_dict" in ckpt:
                return ckpt["model_state_dict"], ckpt
            if "state_dict" in ckpt:
                return ckpt["state_dict"], ckpt

            tensor_values = [v for v in ckpt.values() if torch.is_tensor(v)]
            if len(tensor_values) == len(ckpt) and len(ckpt) > 0:
                return ckpt, {}

        raise ValueError("Unsupported checkpoint format. Expected model_state_dict/state_dict or a raw state dict.")

    def _load_low_quality_model(self, model_name: str | None = None):
        model_name = model_name or self.LOW_QUALITY_MODEL_NAME
        if self._low_quality_model is not None and self._low_quality_model_name == model_name:
            return self._low_quality_model, self._low_quality_meta or {}

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_path = folder_paths.get_full_path("upscale_models", model_name)
        if model_path is None or not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model not found in upscale_models: {model_name}")

        ckpt = self._load_checkpoint_file(model_path, device)
        state_dict, meta = self._extract_state_dict(ckpt)

        model = ResidualUNet().to(device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        self._low_quality_model = model
        self._low_quality_model_name = model_name
        self._low_quality_meta = meta if isinstance(meta, dict) else {}
        return model, self._low_quality_meta

    def denoise_rgb01_frames(
        self,
        frames_rgb01: np.ndarray,
        batch_size: int | None = None,
        strength: float | None = None,
        model_name: str | None = None,
    ) -> np.ndarray:
        if frames_rgb01 is None or len(frames_rgb01) == 0:
            return frames_rgb01

        model = self._load_denoise_model(model_name=model_name)
        batch_size = int(batch_size or self.DENOISE_BATCH_SIZE)
        strength = float(self.DENOISE_STRENGTH if strength is None else strength)

        original = torch.from_numpy(frames_rgb01.astype(np.float32)).permute(0, 3, 1, 2).contiguous().to("cuda")

        last = original[-1:].clone()
        x, h, w = self._pad_tensor(last)

        out_batches = []
        with torch.no_grad():
            for i in range(0, x.shape[0], batch_size):
                x_batch = x[i:i + batch_size]
                y_batch = model(x_batch)
                y_batch = y_batch[:, :, :h, :w]
                out_batches.append(y_batch)

        denoised_last = torch.cat(out_batches, dim=0)
        mixed_last = last * (1.0 - strength) + denoised_last * strength
        original[-1:] = mixed_last

        y = original.permute(0, 2, 3, 1).contiguous().clamp(0.0, 1.0)
        return y.detach().cpu().numpy().astype(np.float32)

    def ccsr_rgb01_frames(self, frames_rgb01: np.ndarray, model_name: str | None = None) -> np.ndarray:
        if frames_rgb01 is None or len(frames_rgb01) == 0:
            return frames_rgb01

        nodes_module = self._load_ccsr_nodes_module()
        ccsr_model = self._load_ccsr_model(model_name=model_name)
        upscaler = nodes_module.CCSR_Upscale()

        out = frames_rgb01.astype(np.float32).copy()
        last = out[-1]
        orig_h, orig_w = last.shape[:2]

        pre_w = max(1, int(round(orig_w * float(self.CCSR_PRE_UPSCALE))))
        pre_h = max(1, int(round(orig_h * float(self.CCSR_PRE_UPSCALE))))
        last_x2 = self._resize_rgb01(last, pre_w, pre_h, interpolation=self.CCSR_RESIZE_METHOD)

        image_t = torch.from_numpy(last_x2).unsqueeze(0)
        ccsr_out = upscaler.process(
            ccsr_model,
            image_t,
            self.CCSR_RESIZE_METHOD,
            1.0,
            int(self.CCSR_STEPS),
            float(self.CCSR_T_MAX),
            float(self.CCSR_T_MIN),
            int(self.CCSR_TILE_SIZE),
            int(self.CCSR_TILE_STRIDE),
            self.CCSR_COLOR_FIX_TYPE,
            bool(self.CCSR_KEEP_MODEL_LOADED),
            int(self.CCSR_VAE_TILE_SIZE_ENCODE),
            int(self.CCSR_VAE_TILE_SIZE_DECODE),
            self.CCSR_SAMPLING_METHOD,
            int(self.CCSR_SEED),
        )[0]

        ccsr_last = ccsr_out[0].detach().cpu().numpy().astype(np.float32)
        ccsr_last = self._resize_rgb01(ccsr_last, orig_w, orig_h, interpolation=self.CCSR_RESIZE_METHOD)
        out[-1] = ccsr_last
        return out

    def low_quality_rgb01_frames(
        self,
        frames_rgb01: np.ndarray,
        model_name: str | None = None,
        strength: float | None = None,
        residual_scale: float | None = None,
    ) -> np.ndarray:
        if frames_rgb01 is None or len(frames_rgb01) == 0:
            return frames_rgb01

        model, meta = self._load_low_quality_model(model_name=model_name)
        device = next(model.parameters()).device
        strength = float(self.LOW_QUALITY_STRENGTH if strength is None else strength)
        residual_scale = float(self.LOW_QUALITY_RESIDUAL_SCALE if residual_scale is None else residual_scale)

        out = frames_rgb01.astype(np.float32).copy()
        last = torch.from_numpy(out[-1]).unsqueeze(0).movedim(-1, 1).to(device)

        with torch.no_grad():
            pred, _ = model(last, strength=strength, residual_scale=residual_scale)

        pred = pred.movedim(1, -1).clamp(0.0, 1.0).detach().cpu().numpy().astype(np.float32)
        out[-1] = pred[0]

        if isinstance(meta, dict) and meta.get("config") is not None:
            print(f"[TSColorMatchSequentialBias] low quality config: {meta['config']}")

        if device.type == "cuda":
            torch.cuda.empty_cache()

        return out

    def _downscale_mode_settings(self, mode: str) -> dict[str, str]:
        presets = {
            "soft": {
                "crf": "20",
                "preset": "veryfast",
                "vf": "format=yuv420p",
            },
            "tiktok": {
                "crf": "27",
                "preset": "veryfast",
                "vf": "scale=iw*0.75:ih*0.75:flags=bicubic,scale=iw/0.75:ih/0.75:flags=bicubic,format=yuv420p",
            },
            "hard": {
                "crf": "32",
                "preset": "veryfast",
                "vf": "scale=iw*0.6:ih*0.6:flags=bilinear,scale=iw/0.6:ih/0.6:flags=bilinear,format=yuv420p",
            },
        }
        if mode not in presets:
            raise ValueError(f"Unknown downscale mode: {mode}")
        return presets[mode]

    def _run_subprocess(self, cmd, input_bytes=None):
        try:
            result = subprocess.run(
                cmd,
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            return result
        except FileNotFoundError as e:
            raise RuntimeError("ffmpeg not found. Install ffmpeg and make sure it is in PATH.") from e
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode("utf-8", errors="ignore")
            stdout = e.stdout.decode("utf-8", errors="ignore")
            raise RuntimeError(f"Command failed:\n{' '.join(cmd)}\n\nSTDOUT:\n{stdout}\n\nSTDERR:\n{stderr}") from e

    def downscale_rgb01_frames(self, frames_rgb01: np.ndarray, mode: str | None = None) -> np.ndarray:
        if frames_rgb01 is None or len(frames_rgb01) == 0:
            return frames_rgb01

        mode = mode or self.DOWNGRADE_MODE
        settings = self._downscale_mode_settings(mode)

        frames = np.clip(frames_rgb01.astype(np.float32), 0.0, 1.0)
        frames_u8 = np.clip(np.round(frames * 255.0), 0.0, 255.0).astype(np.uint8)

        batch, height, width, channels = frames_u8.shape
        if channels != 3:
            raise ValueError(f"Expected RGB frames with 3 channels, got {channels}")

        with tempfile.TemporaryDirectory(prefix="ts_downscaler_") as tmp_dir:
            video_path = os.path.join(tmp_dir, "compressed.mp4")

            encode_cmd = [
                "ffmpeg",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(self.DOWNGRADE_TARGET_FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                settings["preset"],
                "-crf",
                settings["crf"],
                "-vf",
                settings["vf"],
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                video_path,
            ]
            self._run_subprocess(encode_cmd, input_bytes=frames_u8.tobytes())

            decode_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                video_path,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-vsync",
                "0",
                "-vframes",
                str(batch),
                "-",
            ]
            result = self._run_subprocess(decode_cmd)
            raw = result.stdout

            expected_size = batch * height * width * 3
            if len(raw) != expected_size:
                raise RuntimeError(
                    f"Decoded frame size mismatch. Expected {expected_size} bytes, got {len(raw)} bytes."
                )

            out = np.frombuffer(raw, dtype=np.uint8).reshape(batch, height, width, 3)
            return np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0).astype(np.float32)


    def process_reference_rgb01_frames(
        self,
        frames_rgb01: np.ndarray,
        use_denoised: bool = False,
        use_ccsr: bool = False,
        use_low_quality: bool = False,
        use_tiktok: bool = False,
    ) -> np.ndarray:
        if frames_rgb01 is None or len(frames_rgb01) == 0:
            return frames_rgb01

        out_frames: list[np.ndarray] = []
        for i in range(int(frames_rgb01.shape[0])):
            cur = frames_rgb01[i:i + 1].astype(np.float32)
            if use_denoised:
                cur = self.denoise_rgb01_frames(
                    cur,
                    batch_size=self.DENOISE_BATCH_SIZE,
                    strength=self.DENOISE_STRENGTH,
                    model_name=self.DENOISE_MODEL_NAME,
                )
            if use_ccsr:
                cur = self.ccsr_rgb01_frames(cur, model_name=self.CCSR_MODEL_NAME)
            if use_low_quality:
                cur = self.low_quality_rgb01_frames(
                    cur,
                    model_name=self.LOW_QUALITY_MODEL_NAME,
                    strength=self.LOW_QUALITY_STRENGTH,
                    residual_scale=self.LOW_QUALITY_RESIDUAL_SCALE,
                )
            if use_tiktok:
                cur = self.downscale_rgb01_frames(cur, mode=self.DOWNGRADE_MODE)
            out_frames.append(cur[0])
        return np.stack(out_frames, axis=0).astype(np.float32)

    def process_window_rgb01(
        self,
        vids_rgb01: np.ndarray,
        prev_tail_bgr8: list[np.ndarray] | None,
        ref_rgb01: np.ndarray | None = None,
        use_denoised: bool = False,
        use_ccsr: bool = False,
        use_low_quality: bool = False,
        use_tiktok: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        raw_frames_bgr8 = [self._rgb01_to_bgr8(fr.astype(np.float32)) for fr in vids_rgb01]

        processed_frames_bgr8: list[np.ndarray] = []
        if prev_tail_bgr8 is None and ref_rgb01 is not None:
            ref_bgr8 = self._rgb01_to_bgr8(ref_rgb01.astype(np.float32))
            prev_tail_bgr8 = [ref_bgr8] * int(self.TAIL_WIN)

        if prev_tail_bgr8 is None:
            processed_frames_bgr8 = raw_frames_bgr8
        else:
            target_m, target_s = self._compute_stats(prev_tail_bgr8)
            h1 = min(int(self.HEAD_WIN), len(raw_frames_bgr8))
            source_m, source_s = self._compute_stats(raw_frames_bgr8[:h1])
            for fr_bgr8 in raw_frames_bgr8:
                rgb01 = self._apply_color_transfer_rgb01(fr_bgr8, target_m, target_s, source_m, source_s)
                processed_frames_bgr8.append(self._rgb01_to_bgr8(rgb01))

        out_rgb01 = np.stack([self._bgr8_to_rgb01(fr) for fr in processed_frames_bgr8], axis=0).astype(np.float32)

        if use_denoised:
            out_rgb01 = self.denoise_rgb01_frames(
                out_rgb01,
                batch_size=self.DENOISE_BATCH_SIZE,
                strength=self.DENOISE_STRENGTH,
                model_name=self.DENOISE_MODEL_NAME,
            )

        if use_ccsr:
            out_rgb01 = self.ccsr_rgb01_frames(out_rgb01, model_name=self.CCSR_MODEL_NAME)

        if use_low_quality:
            out_rgb01 = self.low_quality_rgb01_frames(
                out_rgb01,
                model_name=self.LOW_QUALITY_MODEL_NAME,
                strength=self.LOW_QUALITY_STRENGTH,
                residual_scale=self.LOW_QUALITY_RESIDUAL_SCALE,
            )

        if use_tiktok:
            out_rgb01 = self.downscale_rgb01_frames(out_rgb01, mode=self.DOWNGRADE_MODE)

        final_frames_bgr8 = [self._rgb01_to_bgr8(fr) for fr in out_rgb01]
        tw = min(int(self.TAIL_WIN), len(final_frames_bgr8))
        next_tail = final_frames_bgr8[max(0, len(final_frames_bgr8) - tw):]
        return out_rgb01, next_tail

    def process(self, images, chunk_size: int):
        images_np = images.detach().cpu().numpy()
        n = int(images_np.shape[0]) if images_np is not None else 0
        if n <= 0:
            return (images,)

        h = int(images_np.shape[1])
        w = int(images_np.shape[2])

        out_dir = folder_paths.get_output_directory()
        run_id = uuid.uuid4().hex[:10]
        base_name = f"matched_sequential_transfer_{run_id}"

        tmp_dir = os.path.join(out_dir, f".tmp_{base_name}")
        os.makedirs(tmp_dir, exist_ok=True)

        final_path_tmp = os.path.join(tmp_dir, f"{base_name}.mp4")
        final_path = os.path.join(out_dir, f"{base_name}.mp4")

        out_final = None
        out_frames_rgb01: list[np.ndarray] = []

        fps = int(self.FPS)
        tail_win = int(self.TAIL_WIN)
        save_temp_chunks = bool(self.SAVE_TEMP_CHUNKS)

        try:
            out_final = self._ensure_mp4v_writer(final_path_tmp, fps, w, h)

            ci = 0
            prev_modified_tail_bgr8: list[np.ndarray] = []

            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                raw_frames_rgb01 = images_np[start:end].astype(np.float32)
                ref_rgb01 = raw_frames_rgb01[0] if ci == 0 else None
                processed_rgb01, prev_modified_tail_bgr8 = self.process_window_rgb01(
                    raw_frames_rgb01,
                    prev_modified_tail_bgr8 if ci > 0 else None,
                    ref_rgb01=ref_rgb01,
                    use_denoised=False,
                    use_ccsr=False,
                )
                processed_frames_bgr8 = [self._rgb01_to_bgr8(fr) for fr in processed_rgb01]

                for fr_bgr8 in processed_frames_bgr8:
                    out_final.write(fr_bgr8)
                    out_frames_rgb01.append(self._bgr8_to_rgb01(fr_bgr8))

                if save_temp_chunks:
                    chunk_filename_tmp = os.path.join(tmp_dir, f"chunk_{ci:03d}.mp4")
                    out_chunk = self._ensure_mp4v_writer(chunk_filename_tmp, fps, w, h)
                    for fr_bgr8 in processed_frames_bgr8:
                        out_chunk.write(fr_bgr8)
                    out_chunk.release()

                ci += 1

            out_final.release()
            out_final = None
            shutil.move(final_path_tmp, final_path)

        finally:
            if out_final is not None:
                try:
                    out_final.release()
                except Exception:
                    pass
            try:
                if os.path.isdir(tmp_dir):
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass

        out_tensor = torch.from_numpy(np.stack(out_frames_rgb01, axis=0).astype(np.float32))
        return (out_tensor,)
