"""Optional local depth inference. No model code is chosen by the photo spec. No downloads."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from time import perf_counter
import cv2 as cv
import numpy as np
from quality import check, file_id

# Only these public checkpoints are interpreted by these adapters. Unrelated
# ONNX graphs or checkpoints require an explicit adapter, not a renamed file.
WEIGHTS = {
    "v2": (
        "onnx-community/depth-anything-v2-small",
        "4472b7362082ad9968fee890ca0f1e5aca36b93d",
        "onnx/model.onnx",
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    "da3": (
        "depth-anything/DA3-SMALL",
        "e08cab65ca0ec38e7826075418411ab90cab4da3",
        "model.safetensors",
        "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf",
    ),
}

# Optional local installation only. Never import Python from a path in a job
# document or from the directory adjacent to a user-supplied checkpoint.
RUNTIME = Path(__file__).resolve().parents[1] / "assets" / "cue_runtime"


def default_weights(backend):
    return RUNTIME / Path(WEIGHTS[backend][2]).name


def decode(path, width):
    """Use the full, upright frame. Do not silently rotate a registered image."""
    from PIL import Image

    with Image.open(path) as im:
        check(
            im.getexif().get(274, 1) in (0, 1), "Bake EXIF orientation before registering and generating maps"
        )
        W, H = im.size
        check(min(W, H) > 0 and W * H <= 100_000_000, "Source too large for a study sheet")
    im = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION)
    check(im is not None and im.shape[:2] == (H, W), "Could not decode registered image")
    h = max(14, round((H / W) * width / 14) * 14)
    check(112 <= h <= 1120, "Choose camera frames with ordinary landscape or portrait aspect ratios")
    resized = cv.resize(im, (width, h), interpolation=cv.INTER_AREA if width <= W else cv.INTER_CUBIC)
    return cv.cvtColor(resized, cv.COLOR_BGR2RGB), (W, H)


def resized_K(cam, shape):
    h, w = shape
    W, H = cam["width"], cam["height"]
    x, y = cam.get("principal", [W * 0.5, H * 0.5])
    f = cam["f_px"]
    return np.array([[f * w / W, 0, x * w / W], [0, f * h / H, y * h / H], [0, 0, 1]], np.float32)


def normalize(images):
    x = np.asarray(images, dtype=np.float32) / 255
    x -= np.float32([0.485, 0.456, 0.406])
    x /= np.float32([0.229, 0.224, 0.225])
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


class Depth:
    def __init__(self, backend, weights, threads=4, device="cpu"):
        t = perf_counter()
        check(backend in WEIGHTS, "Use da3 or v2")
        check(1 <= threads <= 32 and type(threads) is int, "threads must be an integer in 1..32")
        self.backend = backend
        self.device = device
        check(
            weights.is_file() and file_id(weights) == WEIGHTS[backend][-1],
            "Unknown weights. Check the pinned files in references/cues.md",
        )
        if backend == "v2":
            import onnxruntime as ort

            check(device == "cpu", "The v2 adapter uses CPU")
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(
                str(weights), sess_options=options, providers=["CPUExecutionProvider"]
            )
        else:
            local = RUNTIME / "python"
            if local.is_dir() and str(local) not in sys.path:
                sys.path.append(str(local))
            import torch
            from safetensors.torch import load_model
            from depth_anything_3.model.da3 import DepthAnything3Net
            from depth_anything_3.model.cam_enc import CameraEnc
            from depth_anything_3.model.cam_dec import CameraDec
            from depth_anything_3.model.dinov2.dinov2 import DinoV2
            from depth_anything_3.model.dualdpt import DualDPT

            check(device in ("cpu", "cuda"), "Use cpu or cuda")
            check(device == "cpu" or torch.cuda.is_available(), "No CUDA device for this build of torch")
            torch.set_num_threads(threads)
            with redirect_stdout(io.StringIO()), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(7)
                holder = torch.nn.Module()
                holder.model = DepthAnything3Net(
                    net=DinoV2(
                        name="vits",
                        out_layers=[5, 7, 9, 11],
                        alt_start=4,
                        qknorm_start=4,
                        rope_start=4,
                        cat_token=True,
                    ),
                    head=DualDPT(dim_in=768, output_dim=2, features=64, out_channels=[48, 96, 192, 384]),
                    cam_enc=CameraEnc(dim_out=384),
                    cam_dec=CameraDec(dim_in=768),
                )
                # load_model preserves the tied LayerNorm parameters in the published weights.
                load_model(holder, str(weights), strict=True, device="cpu")
            self.net = holder.model.eval().to(device)
        self.started_s = perf_counter() - t

    def __call__(self, images, poses=None):
        check(1 <= len(images) <= 16, "Use 1..16 coherent frames per batch")
        if self.backend == "v2":
            check(poses is None, "v2 is a per-view relative disparity estimator")
            return [
                dict(disparity=self.session.run(["predicted_depth"], {"pixel_values": normalize([im])})[0][0])
                for im in images
            ]
        import torch
        from quality import projection

        check(len(set(im.shape for im in images)) == 1, "Use the same aspect ratio per DA3 set")
        x = torch.from_numpy(normalize(images))[None].to(self.device)
        args = {}
        if poses is not None:
            check(
                len(poses) == len(images) and len(poses) > 1,
                "Pose conditioning requires at least two registered frames",
            )
            for cam in poses:
                projection(cam)
            ext = np.stack(
                [np.diag([1.0, -1.0, -1.0, 1.0]) @ np.linalg.inv(c["matrix_world"]) for c in poses]
            )
            ext = ext @ np.linalg.inv(ext[0])
            dist = np.linalg.norm(np.linalg.inv(ext)[:, :3, 3], axis=1)
            check(np.ptp(dist) > 1e-5, "Cameras have no baseline")
            ext[:, :3, 3] /= max(0.1, float(np.sort(dist)[(len(dist) - 1) // 2]))
            K = np.stack([resized_K(c, images[0].shape[:2]) for c in poses])
            args = dict(
                extrinsics=torch.tensor(ext[None], dtype=torch.float32, device=self.device),
                intrinsics=torch.tensor(K[None], dtype=torch.float32, device=self.device),
            )
        with torch.inference_mode(), redirect_stdout(io.StringIO()):
            pred = self.net(x, **args)
            data = {
                k: pred[k][0].detach().cpu().float().numpy()
                for k in ("depth", "depth_conf", "intrinsics", "extrinsics")
            }
        return [{k: v[i] for k, v in data.items()} for i in range(len(images))]
