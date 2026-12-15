"""Scene captioning with a pretrained BLIP model. Loaded lazily."""

_processor = None
_model = None
MODEL_NAME = "Salesforce/blip-image-captioning-base"


def _load():
    global _processor, _model
    if _model is None:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        _processor = BlipProcessor.from_pretrained(MODEL_NAME)
        _model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
        _model.eval()
        _model.to("cpu")
    return _processor, _model


def caption_image(image) -> str:
    """Return a one-line scene caption for a PIL image, e.g. 'A busy street...'"""
    import torch

    processor, model = _load()
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=40, num_beams=4)
    caption = processor.decode(output_ids[0], skip_special_tokens=True).strip()
    return " ".join(caption.split())
