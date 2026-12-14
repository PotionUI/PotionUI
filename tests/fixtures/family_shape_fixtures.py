from __future__ import annotations

DEFAULT_SHAPE = (128, 128)

FAMILY_OVERRIDES: dict[str, dict[str, tuple[int, ...]]] = {
    "z_image": {"cap_embedder.1.weight": (3840, 128)},
}

FAMILY_KEYS: dict[str, tuple[str, ...]] = {
    "flux1": (
        "double_blocks.0.img_attn.norm.key_norm.scale",
        "img_in.weight",
    ),
    "flux2": (
        "double_blocks.0.img_attn.norm.key_norm.scale",
        "double_stream_modulation_img.lin.weight",
        "img_in.weight",
    ),
    "flux3": (
        "early_stream_modulations.image.lin.weight",
        "content_mode_blocks.image.0.q_proj.weight",
        "txt_in.weight",
        "emb_in.image.weight",
        "txt_mode_blocks.0.q_proj.weight",
        "single_blocks.0.q_proj.weight",
        "single_blocks.0.mlp_out.weight",
        "single_blocks.0.norm.query_norm.scale",
    ),
    "moss_image": (
        "shared_block_modulation.weight",
        "layers.0.proj.ffn_up_gate.weight",
        "layers.0.q_norm.weight",
        "text_embedder.proj.weight",
        "video_embedder.weight",
        "time_embedding.0.weight",
    ),
    "krea2": (
        "txtfusion.projector.weight",
        "first.weight",
        "blocks.0.attn.qknorm.qnorm.scale",
        "blocks.0.attn.wk.weight",
        "txtmlp.1.weight",
        "txtfusion.layerwise_blocks.0.attn.qknorm.qnorm.scale",
        "txtfusion.layerwise_blocks.0.attn.wk.weight",
        "blocks.0.mlp.gate.weight",
        "tmlp.0.weight",
    ),
    "qwen_image21": (
        "modulation.1.weight",
        "txt_in.text_norm.weight",
        "img_in.weight",
        "transformer_blocks.0.attn.norm_q.weight",
        "transformer_blocks.0.img_mlp.gate_layer.weight",
        "proj_out.weight",
        "txt_in.in_layer.weight",
    ),
    "qwen_image": (
        "transformer_blocks.0.attn.add_q_proj.weight",
        "txt_norm.weight",
        "img_in.weight",
        "transformer_blocks.0.attn.norm_q.weight",
        "proj_out.weight",
        "txt_in.weight",
    ),
    "wan": (
        "head.modulation",
        "head.head.weight",
        "patch_embedding.weight",
        "blocks.0.ffn.0.weight",
        "text_embedding.0.weight",
    ),
    "ltxv": (
        "adaln_single.emb.timestep_embedder.linear_1.weight",
        "patchify_proj.weight",
        "proj_out.weight",
        "transformer_blocks.0.attn2.to_k.weight",
    ),
    "ltxav": (
        "adaln_single.emb.timestep_embedder.linear_1.weight",
        "patchify_proj.weight",
        "audio_adaln_single.linear.weight",
        "proj_out.weight",
        "transformer_blocks.0.attn2.to_k.weight",
        "audio_patchify_proj.weight",
        "transformer_blocks.0.audio_attn2.to_k.weight",
    ),
    "z_image": (
        "cap_embedder.1.weight",
        "x_embedder.weight",
        "layers.0.feed_forward.w1.weight",
    ),
    "anima": (
        "llm_adapter.blocks.0.cross_attn.q_proj.weight",
        "x_embedder.proj.1.weight",
        "final_layer.linear.weight",
        "blocks.0.self_attn.q_norm.weight",
        "blocks.0.cross_attn.k_proj.weight",
        "blocks.0.adaln_modulation_self_attn.1.weight",
        "blocks.0.mlp.layer1.weight",
        "llm_adapter.blocks.0.cross_attn.q_norm.weight",
        "llm_adapter.embed.weight",
        "llm_adapter.blocks.0.cross_attn.k_proj.weight",
    ),
    "seedvr2_3b": (
        "vid_in.proj.weight",
        "blocks.0.ada.vid.attn_shift",
        "blocks.0.mlp.vid.proj_in_gate.weight",
        "blocks.0.attn.norm_q.vid.weight",
        "vid_out.proj.weight",
        "txt_in.weight",
        "emb_in.proj_out.weight",
        "blocks.0.attn.proj_qkv.vid.weight",
        "blocks.0.mlp.vid.proj_in.weight",
    ),
    "seedvr2_7b": (
        "vid_in.proj.weight",
        "blocks.0.ada.vid.attn_shift",
        "blocks.0.attn.norm_q.vid.weight",
        "vid_out.proj.weight",
        "txt_in.weight",
        "emb_in.proj_out.weight",
        "blocks.0.attn.proj_qkv.vid.weight",
        "blocks.0.mlp.vid.proj_in.weight",
    ),
    "ideogram46": (
        "embed_image_indicator.weight",
        "llm_cond_proj.weight",
        "llm_cond_norm.weight",
        "input_proj.weight",
        "adaln_proj.weight",
        "layers.0.attention.norm_q.weight",
        "layers.0.feed_forward.w1.weight",
        "ref_latent_proj.weight",
    ),
    "minimax_h3_image": (
        "video_patch_proj.weight",
        "condition_proj.weight",
        "blocks.0.attn.q_norm.weight",
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.mlp.fc1.weight",
        "final_layer.video_out.weight",
        "rope.inv_freq",
        "adaln_t_table",
    ),
    "minimax_h3": (
        "video_patch_proj.weight",
        "audio_patch_proj.weight",
        "blocks.0.attn.q_norm.weight",
        "blocks.0.attn.qkv_proj.weight",
        "blocks.0.mlp.fc1.weight",
        "final_layer.video_out.weight",
        "final_layer.audio_out.weight",
        "condition_proj.weight",
        "rope.inv_freq",
        "time_embedder.proj_in.weight",
        "time_embedder.proj_out.weight",
    ),
    "minimax_music3": (
        "cond_layer_logits",
        "latent_conditioners.0.weight",
        "diffusion_transformer.transformer.layers.0.self_attn.to_qkv.weight",
        "diffusion_transformer.transformer.layers.0.ff.ff.2.weight",
        "diffusion_transformer.transformer.project_out.weight",
        "diffusion_transformer.transformer.rotary_pos_emb.inv_freq",
        "diffusion_transformer.timestep_features.weight",
    ),
    "yue2": (
        "vae2llm.weight",
        "model.layers.0.nar_self_attn.q_proj.weight",
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ),
    "trellis2": (
        "model.structure_model.input_layer.weight",
        "model.structure_model.out_layer.weight",
        "model.structure_model.blocks.0.cross_attn.to_kv.weight",
        "model.structure_model.blocks.0.self_attn.q_rms_norm.gamma",
        "model.img2shape.input_layer.weight",
        "model.img2shape.out_layer.weight",
        "model.img2shape.blocks.0.cross_attn.to_kv.weight",
        "model.img2shape.blocks.0.self_attn.q_rms_norm.gamma",
        "model.img2shape_512.input_layer.weight",
        "model.img2shape_512.out_layer.weight",
        "model.img2shape_512.blocks.0.cross_attn.to_kv.weight",
        "model.img2shape_512.blocks.0.self_attn.q_rms_norm.gamma",
        "model.shape2txt.input_layer.weight",
        "model.shape2txt.out_layer.weight",
        "model.shape2txt.blocks.0.cross_attn.to_kv.weight",
        "model.shape2txt.blocks.0.self_attn.q_rms_norm.gamma",
    ),
}

EXPECTED_FAMILY: dict[str, tuple[str, str | None]] = {
    "flux1": ("flux", "flux1"),
    "flux2": ("flux", "flux2"),
    "flux3": ("flux3", "flux3_klein_base"),
    "moss_image": ("moss_image", None),
    "krea2": ("krea2", None),
    "qwen_image21": ("qwen_image21", None),
    "qwen_image": ("qwen_image", None),
    "wan": ("wan", "t2v"),
    "ltxv": ("ltx", "ltxv"),
    "ltxav": ("ltx", "ltxav"),
    "z_image": ("z_image", None),
    "anima": ("anima", None),
    "seedvr2_3b": ("seedvr2", "3b"),
    "seedvr2_7b": ("seedvr2", "7b"),
    "minimax_h3": ("minimax_h3", None),
    "ideogram46": ("ideogram4", "ideogram46"),
    "minimax_h3_image": ("minimax_h3_image", None),
    "minimax_music3": ("minimax_music3", None),
    "yue2": ("yue2", None),
    "trellis2": ("trellis2", None),
}


def _deepseek_ocr_shapes() -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    sam = "model.sam_model."
    shapes[sam + "patch_embed.proj.weight"] = (32, 3, 4, 4)
    shapes[sam + "patch_embed.proj.bias"] = (32,)
    shapes[sam + "pos_embed"] = (1, 8, 8, 32)
    for index in range(4):
        block = f"{sam}blocks.{index}."
        rel = 15 if index in (1, 3) else 5
        shapes.update({
            block + "norm1.weight": (32,), block + "norm1.bias": (32,),
            block + "attn.qkv.weight": (96, 32), block + "attn.qkv.bias": (96,),
            block + "attn.proj.weight": (32, 32), block + "attn.proj.bias": (32,),
            block + "attn.rel_pos_h": (rel, 16), block + "attn.rel_pos_w": (rel, 16),
            block + "norm2.weight": (32,), block + "norm2.bias": (32,),
            block + "mlp.lin1.weight": (48, 32), block + "mlp.lin1.bias": (48,),
            block + "mlp.lin2.weight": (32, 48), block + "mlp.lin2.bias": (32,),
        })
    shapes.update({
        sam + "neck.0.weight": (16, 32, 1, 1), sam + "neck.1.weight": (16,), sam + "neck.1.bias": (16,),
        sam + "neck.2.weight": (16, 16, 3, 3), sam + "neck.3.weight": (16,), sam + "neck.3.bias": (16,),
        sam + "net_2.weight": (64, 16, 3, 3), sam + "net_3.weight": (128, 64, 3, 3),
    })
    clip = "model.vision_model."
    shapes.update({
        clip + "embeddings.class_embedding": (128,),
        clip + "embeddings.patch_embedding.weight": (128, 3, 14, 14),
        clip + "embeddings.position_embedding.weight": (5, 128),
        clip + "pre_layrnorm.weight": (128,), clip + "pre_layrnorm.bias": (128,),
    })
    for index in range(2):
        layer = f"{clip}transformer.layers.{index}."
        shapes.update({
            layer + "layer_norm1.weight": (128,), layer + "layer_norm1.bias": (128,),
            layer + "layer_norm2.weight": (128,), layer + "layer_norm2.bias": (128,),
            layer + "self_attn.qkv_proj.weight": (384, 128), layer + "self_attn.qkv_proj.bias": (384,),
            layer + "self_attn.out_proj.weight": (128, 128), layer + "self_attn.out_proj.bias": (128,),
            layer + "mlp.fc1.weight": (96, 128), layer + "mlp.fc1.bias": (96,),
            layer + "mlp.fc2.weight": (128, 96), layer + "mlp.fc2.bias": (128,),
        })
    shapes.update({
        "model.projector.layers.weight": (256, 256), "model.projector.layers.bias": (256,),
        "model.image_newline": (256,), "model.view_seperator": (256,),
        "model.embed_tokens.weight": (96, 256), "model.norm.weight": (256,), "lm_head.weight": (96, 256),
    })
    for index in range(3):
        layer = f"model.layers.{index}."
        shapes.update({
            layer + "input_layernorm.weight": (256,), layer + "post_attention_layernorm.weight": (256,),
            layer + "self_attn.q_proj.weight": (256, 256), layer + "self_attn.k_proj.weight": (256, 256),
            layer + "self_attn.v_proj.weight": (256, 256), layer + "self_attn.o_proj.weight": (256, 256),
        })
        if index == 0:
            shapes.update({
                layer + "mlp.gate_proj.weight": (80, 256), layer + "mlp.up_proj.weight": (80, 256),
                layer + "mlp.down_proj.weight": (256, 80),
            })
            continue
        shapes[layer + "mlp.gate.weight"] = (6, 256)
        for expert in [f"experts.{e}." for e in range(6)] + ["shared_experts."]:
            shapes.update({
                f"{layer}mlp.{expert}gate_proj.weight": (24, 256), f"{layer}mlp.{expert}up_proj.weight": (24, 256),
                f"{layer}mlp.{expert}down_proj.weight": (256, 24),
            })
    return shapes


DEEPSEEK_OCR_SHAPES = _deepseek_ocr_shapes()
FAMILY_KEYS["deepseek_ocr"] = tuple(DEEPSEEK_OCR_SHAPES)
FAMILY_OVERRIDES["deepseek_ocr"] = DEEPSEEK_OCR_SHAPES
EXPECTED_FAMILY["deepseek_ocr"] = ("deepseek_ocr", None)


def family_shapes(name: str, **overrides: tuple[int, ...]) -> dict[str, tuple[int, ...]]:
    shapes = {key: DEFAULT_SHAPE for key in FAMILY_KEYS[name]}
    shapes.update(FAMILY_OVERRIDES.get(name, {}))
    shapes.update(overrides)
    return shapes
