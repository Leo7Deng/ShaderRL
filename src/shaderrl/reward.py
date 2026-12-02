import torch
from dreamsim import dreamsim
from PIL import Image

device = "cuda"
model, preprocess = dreamsim(pretrained=True, device=device)

BATCH_SIZE = 64


def embed_images(images: list[Image.Image]) -> torch.Tensor:
    """Run images through DreamSim. Returns one row of numbers per image."""
    rows = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(images), BATCH_SIZE):
            batch = [preprocess(image) for image in images[i : i + BATCH_SIZE]]
            batch = torch.cat(batch).to(device)
            rows.append(model.embed(batch).float())
    return torch.cat(rows)


def score_images(images: list[Image.Image | None], target_embeds: torch.Tensor) -> list[float]:
    """Score each image against its target. 1 is identical, lower is worse.

    target_embeds has one row per image, from embed_images.
    An image that failed to render (None) scores 0.
    """
    scores = [0.0] * len(images)
    good = [i for i in range(len(images)) if images[i] is not None]
    if len(good) == 0:
        return scores

    embeds = embed_images([images[i] for i in good])
    targets = target_embeds[good]
    similarity = torch.nn.functional.cosine_similarity(embeds, targets, dim=-1)
    for i, value in zip(good, similarity.tolist()):
        scores[i] = value
    return scores


def reward(output_image: Image.Image | None, target_image: Image.Image) -> float:
    """Score one image against one target."""
    return score_images([output_image], embed_images([target_image]))[0]