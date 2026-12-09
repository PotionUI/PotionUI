from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

from src.pipelines.pipes._shared.generation.clip_batch import SequentialWindowClipTextEncoder
from src.platform.runtime.native.text_encoders import prompt_embed_key


class Ideogram4ClipTextEncoder(SequentialWindowClipTextEncoder):
    cache_tag = "ideogram4_te"

    def __init__(self, encoder=None, *, device: str = "cuda", model_fingerprint: Optional[str] = None,
                 te_loader: Optional[Callable[[], Any]] = None, edit: bool = False) -> None:
        super().__init__(encoder, device=device, model_fingerprint=model_fingerprint, te_loader=te_loader)
        self.edit = bool(edit)

    def _encode_fn_and_key(self, request: Dict[str, Any]) -> Tuple[Callable[[], Any], Optional[str]]:
        prompt = request["prompt"]
        edit = self.edit

        def _encode():
            return self.encoder.encode([prompt], edit=edit), {}

        template = "edit" if edit else "generate"
        return _encode, prompt_embed_key(self._model_fingerprint, self.cache_tag, prompt, template)
