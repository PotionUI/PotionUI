"""What a pipe emits while it runs.

A pipe returns its `PipeOutput` once, at the end; everything it wants the user
to see *during* the run - preview images, progress, the seed it drew, the models
it loaded, the finished gallery - it emits as a `GenerationOutput` through the
`generation_outputs` callable it is handed. These are the types it emits.

They are pure data. Deciding what to do with an emitted output (save it, encode
it, push it over the WebSocket) is the generation feature's job, not a pipe's.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Tuple, Any, Literal, List, Dict, Optional
from pathlib import Path

from PIL import Image


@dataclass
class Icon:
    """Glyph shown next to a progress line, by name plus an optional effect."""
    name: str
    effect: str = None


@dataclass
class Progress:
    """How far a pipe has got: `current` of `max` units of its own choosing."""
    current: int
    max: int


@dataclass(kw_only=True)
class GenerationOutput:
    pipe_id: int = None  # Index of the pipe that generated this output
    pipe_name: str = None  # Name of the pipe that generated this output


def _force_eager_decode(image: Any) -> None:
    """
    Force a lazily-opened PIL image to fully decode its pixel data now.

    Pipes run on a worker thread (asyncio.to_thread), while OutputBridge
    dispatches outputs on the event-loop thread, where the output handlers
    (e.g. image_handler.create_base64_image) touch the same PIL Image object.
    PIL.Image.open() is lazy - it only reads the header - so if a freshly
    opened image is emitted without decoding it first, two threads end up
    driving the same lazy decoder over the same open file object at once,
    which manifests as spurious "unrecognized data stream contents" /
    "broken PNG file" errors on perfectly valid images. Calling .load() here,
    at construction time on the producing pipe's thread, forces the decode
    to happen before the output can ever reach another thread. Do not remove
    this "optimization" - it exists to close that race.
    """
    if image is None:
        return
    # fp is None once a PIL image has been fully loaded/decoded (or was
    # never file-backed, e.g. Image.new()/fromarray()) - nothing to do.
    if getattr(image, "fp", None) is None:
        return
    if not hasattr(image, "load"):
        return
    image.load()


@dataclass
class ImageGenerationOutput(GenerationOutput):
    image: Image
    temporary: bool = True  # True = don't save, False = save image
    isArtifact: bool = False  # True = show in artifacts/history, False = show in workbench
    derived: bool = False  # True = produced from another final image of this generation
    label: str = None  # Label for artifacts (e.g., "Control Image", "Preprocessed Image")
    seed: int = None
    resolution: Tuple[int, int] = None
    sampler: str = None
    clip_skip: int = None
    cfg: float = None
    denoise: float = None
    step: int = None
    prompt_index: int = None
    prompt_text: str = None

    def __post_init__(self):
        _force_eager_decode(self.image)


@dataclass
class PreviewClipGenerationOutput(GenerationOutput):
    sprite: Image
    encoded: bytes
    frames: int
    columns: int
    frame_width: int
    frame_height: int
    fps: int
    step: int
    total_steps: int
    source_indices: List[int]
    long_edge: int
    update_index: int = 0
    updates_max: int = 0
    every: int = 0
    temporary: bool = True


@dataclass
class VideoGenerationOutput(GenerationOutput):
    video_path: Path  # Path to the video file
    temporary: bool = True  # True = don't save, False = save video
    derived: bool = False  # True = produced from another final video of this generation
    seed: int = None
    resolution: Tuple[int, int] = None  # Width x Height
    duration: float = None  # Duration in seconds
    fps: float = None  # Frames per second
    sampler: str = None
    clip_skip: int = None
    cfg: float = None
    denoise: float = None
    step: int = None
    motion_strength: float = None  # Video-specific parameter
    prompt_index: int = None
    prompt_text: str = None


@dataclass
class AudioGenerationOutput(GenerationOutput):
    audio_path: Path  # Path to the audio file
    temporary: bool = True  # True = don't save, False = save audio
    track_type: Literal["vocal", "instrumental", "mixed"] = "mixed"  # Type of audio track
    seed: int = None
    duration: float = None  # Duration in seconds
    sample_rate: int = None  # Sample rate in Hz (e.g., 16000, 44100)
    channels: int = None  # Number of audio channels (1=mono, 2=stereo)
    temperature: float = None  # Generation temperature
    top_p: float = None  # Nucleus sampling parameter
    guidance_scale: float = None  # Guidance scale for generation
    segment: int = None  # Segment number for multi-segment generation

@dataclass
class MeshGenerationOutput(GenerationOutput):
    """A 3D mesh a pipe produced, as a self-contained `.glb` on disk.

    Shaped after VideoGenerationOutput rather than ImageGenerationOutput: the
    payload is a file, not an in-memory object, so there is no decode race to
    close and nothing to base64-encode for a preview.

    Deliberately narrower than its siblings. `isArtifact`/`label` are omitted -
    they only mean something together, naming a *secondary* image in the
    artifacts panel, and a mesh is a primary output. Sampling parameters
    (sampler/cfg/step/denoise) are omitted too: no mesh family is wired up yet,
    so their vocabulary would be guesswork. Both are additive later.

    `vertex_count`/`face_count` are the geometry analogue of an image's
    `resolution`. A pipe that already knows them can set them; otherwise the
    handler fills them in from the file itself.
    """
    mesh_path: Path  # Path to the .glb file
    temporary: bool = True  # True = don't save, False = save mesh
    derived: bool = False  # True = produced from another final mesh of this generation
    seed: int = None
    vertex_count: int = None
    face_count: int = None


@dataclass
class VectorGenerationOutput(GenerationOutput):
    svg: str
    temporary: bool = True
    derived: bool = False
    seed: int = None
    width: float = None
    height: float = None
    view_box: Tuple[float, float, float, float] = None


@dataclass
class ProgressGenerationOutput(GenerationOutput):
    state: str
    icon: Icon = None
    title: str = None
    progress: Progress = None
    # Video Director: the segment/shot this progress update belongs to, for a
    # multi-segment chain generation (e.g. `chain_video_wan22`, MiniMax-H3's
    # windowed run) -- `None` for every non-Director pipe and for the
    # document-level progress a Director pipe emits outside its per-segment
    # loop. Lets a film-scoped run light up the active row in the Video
    # Director console (`segment["id"]` from `form.video_director.segments`).
    segment_id: str = None
    current_step_num: int = None
    total_steps: int = None
    bar: bool = True
    item_index: int = None
    item_count: int = None
    item_progress: float = None
    prompt_index: int = None
    prompt_count: int = None


@dataclass
class CompareImagesGenerationOutput(GenerationOutput):
    index: int  # Index of the resource to compare / the resource = Image (when generating more than 1 image)
    compare: Tuple[Any, Image]
    to: Tuple[str, Image]

    def __post_init__(self):
        # Same cross-thread lazy-decode race as ImageGenerationOutput - see
        # _force_eager_decode() docstring.
        if self.compare is not None:
            _force_eager_decode(self.compare[1])
        if self.to is not None:
            _force_eager_decode(self.to[1])


@dataclass
class TextArtifactAction:
    label: str
    field: str
    values: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TextGenerationOutput(GenerationOutput):
    title: str
    text: str
    index: int = 0
    mono: bool = False
    action: TextArtifactAction = None


@dataclass
class ModelFileGenerationOutput(GenerationOutput):
    path: str
    kind: Literal["model", "lora"] = "model"
    model_type: str = "diffusion_model"
    file_name: str = ""
    size_bytes: int = 0
    source_size_bytes: Optional[int] = None
    format: str = ""
    summary: Dict[str, Any] = field(default_factory=dict)
    index: int = 0
    model_id: Optional[str] = None
    indexed: bool = False
    index_warning: Optional[str] = None


@dataclass
class TimerGenerationOutput(GenerationOutput):
    name: str
    value: float
    unit: Literal["s", "ms", "m", "h"] = "s"


@dataclass
class DirectorShotGenerationOutput(GenerationOutput):
    shot_id: str
    status: Literal["queued", "generating", "done", "failed", "skipped", "cancelled"]
    shot_index: int = None
    shot_count: int = None
    progress: float = None
    message: str = None
    video: "VideoGenerationOutput" = None


@dataclass
class GalleryGenerationOutput(GenerationOutput):
    images: List[ImageGenerationOutput]
    videos: List[VideoGenerationOutput] = field(default_factory=list)
    audios: List["AudioGenerationOutput"] = field(default_factory=list)
    meshes: List[MeshGenerationOutput] = field(default_factory=list)
    vectors: List[VectorGenerationOutput] = field(default_factory=list)

@dataclass
class CostGenerationOutput(GenerationOutput):
    model: str
    amount_usd: Optional[Decimal] = None
    source: str = "provider"
    task: Optional[str] = None
    count: int = 1
    params: Dict[str, Any] = field(default_factory=dict)
    outputs: int = 0


@dataclass
class SeedGenerationOutput(GenerationOutput):
    index: int
    seed: int


@dataclass
class RenderedPromptGenerationOutput(GenerationOutput):
    """One image's fully-rendered prompt pair - the provenance sibling of
    SeedGenerationOutput.

    Every dynamic construct in the authored prompt - ``{a|b}`` choices,
    ``${variables}`` and phrasebook-sourced values - is resolved on the
    backend, once per image against ``base_seed + index``
    (``src/features/prompt/expander.py``). This surfaces the concrete text image
    ``index`` actually ran with, exactly the way the seed is surfaced, so the
    pipeline view/history can show what a prompt template expanded to rather
    than the template itself. Transport-only ``pipe_artifact``; like the seed,
    it is not written back to the generation row.
    """
    index: int
    positive: str
    negative: str = ""


@dataclass
class WarmStartGenerationOutput(GenerationOutput):
    """Trajectory warm-start ("iterate mode") telemetry for one image.

    Emitted only when a generation actually resumed from a cached mid-trajectory
    latent (see ``src/platform/runtime/native/sampling/trajectory_cache.py``); a cold run
    emits nothing. ``resume_step``/``steps_skipped`` are the depth the run
    resumed at; ``similarity`` is the cosine between this run's pooled
    conditioning and the cached run's.
    """
    index: int
    resume_step: int
    total_steps: int
    steps_skipped: int
    similarity: float


@dataclass
class DiffTextGenerationOutput(GenerationOutput):
    index: int
    name: str
    diff: str
    # False when the encoder never sends this prompt to the model (a negative
    # prompt at resolved guidance <= 1.0 with NAG off): the text was authored
    # and recorded but has no effect on the output. Defaults True so the
    # positive diff and every already-applied prompt keep their meaning.
    negative_applied: bool = True

@dataclass
class ModelGenerationOutput(GenerationOutput):
    """One entry in a :class:`ModelsGenerationOutput` list.

    The diagnostic fields below (``matched_params`` onward) are ``None`` for
    the stack-identity list a model loader emits up front (what was
    *requested*) and set only on a second, later ``ModelsGenerationOutput`` a
    loader emits once the LoRA stack has actually been applied — the
    per-adapter *application evidence* (see
    ``src.platform.runtime.native.lora.AdapterApplication``), which can
    diverge from the request when a file's keys don't match this
    architecture or carry contributions (e.g. a DoRA magnitude) the delta
    math does not apply.
    """
    name: str
    type: Literal["checkpoint", "upscaler", "lora", "text_encoder", "vae", "other", "embedding"]
    weight: float = None
    matched_params: int = None
    unmatched_keys: int = None
    zero_effect: bool = None
    ignored: List[str] = None
    # A bounded, directory-disambiguating identifier for the underlying LoRA
    # file (see loader_helpers._bounded_source_id) -- `name` alone (a bare
    # filename stem) collapses two same-named files from different
    # directories into one indistinguishable label.
    source_id: str = None
    # A bounded sample (see AdapterApplication.unmatched_sample) of the keys
    # this file's stems failed to resolve, for diagnosing WHY without
    # replaying the request.
    unmatched_sample: List[str] = None
    # Distinguishes WHY a zero-effect adapter had no effect when that is not
    # a key-mapping failure -- today only "window_not_reached" (a step-window
    # LoRA whose selected window never overlaps this run's own step count;
    # see LoraStepWindowHook._warn_unreachable). None (the common case) means
    # the evidence came from a real map_lora_keys attempt and
    # unmatched_keys/ignored already say everything there is to say.
    reason: str = None

@dataclass
class ModelsGenerationOutput(GenerationOutput):
    models: List[ModelGenerationOutput]


@dataclass
class ComfyUIWorkflowGenerationOutput(GenerationOutput):
    """Output containing the built ComfyUI workflow for debugging/display"""
    workflow: Dict[str, Any]  # The complete workflow JSON
    node_count: int = None    # Number of nodes in workflow
    workflow_file: str = None # Original workflow file path


@dataclass
class ParamGenerationOutput(GenerationOutput):
    name: str  # Name of the parameter (e.g., "seed", "cfg", "steps")
    values: List[Any]  # List of values, one per generated image
    meta: Optional[Dict[str, str]] = None
    declared: bool = False


@dataclass
class ErrorGenerationOutput(GenerationOutput):
    """
    Emitted by GenerationEngine when a pipe raises an unhandled exception,
    immediately before re-raising. Lets the WebSocket layer inform the
    frontend of the failure (message_type "generation_error") while the
    exception itself propagates so the backend/status tracker can transition
    the generation to FAILED.
    """
    error: str
    detail: str = None
    error_code: str = None
    message: str = None
    hints: List[str] = None
    pipe_key: str = None
    failed_at_step: str = None


class GenerationExecutionError(Exception):
    """
    Raised by a pipe/backend to signal a real generation failure while
    attaching an optional richer `detail` body (e.g. ComfyUI node errors +
    traceback). GenerationEngine reads `.detail` when building the
    ErrorGenerationOutput so backend-specific detail is preserved instead of
    being overwritten by the Python-side traceback.
    """

    def __init__(self, message: str, *, detail: str = None):
        super().__init__(message)
        self.detail = detail
