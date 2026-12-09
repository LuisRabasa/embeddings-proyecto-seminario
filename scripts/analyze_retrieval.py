"""Analyze retrieval successes and failures from trained checkpoints."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from embeddings.config import Config
from embeddings.data import (
    IdentityImageDataset,
    build_transforms,
    make_open_set_split,
)
from embeddings.evaluate import embed_all
from embeddings.models import EmbeddingModel


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def show_image(ax, path, grayscale):

    with Image.open(path) as img:
        if grayscale:
            ax.imshow(img.convert("L"), cmap="gray")
        else:
            ax.imshow(img.convert("RGB"))

    ax.set_xticks([])
    ax.set_yticks([])


def plot_examples(
    indices, gallery, query, order, sim,
    grayscale, title, output
):

    if len(indices) == 0:
        return

    fig, axes = plt.subplots(
        len(indices), 6,
        figsize=(14, 2.3 * len(indices)),
        squeeze=False
    )

    for row, q in enumerate(indices):

        q_id = query.identities[q]

        ax = axes[row, 0]

        show_image(ax, query.paths[q], grayscale)

        ax.set_title(
            f"Query\nID: {q_id}",
            fontsize=9
        )

        for rank in range(5):

            g = order[q, rank].item()
            g_id = gallery.identities[g]
            score = sim[q, g].item()
            correct = q_id == g_id

            color = "#16803C" if correct else "#C62828"

            ax = axes[row, rank + 1]

            show_image(ax, gallery.paths[g], grayscale)

            ax.set_title(
                f"Top {rank + 1} | {score:.3f}\nID: {g_id}",
                fontsize=9,
                color=color
            )

            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(color)
                spine.set_linewidth(2)

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.97])

    fig.savefig(
        output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output.relative_to(ROOT)}")


def analyze(checkpoint_path):

    checkpoint_path = Path(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    cfg = Config(**checkpoint["config"])

    dataset = Path(cfg.data_root).name

    print(f"\n===== {dataset.upper()} =====")

    # Reconstruct the original open-set split
    split = make_open_set_split(
        Path(cfg.data_root),
        test_frac=cfg.test_frac,
        test_ids=cfg.test_ids,
        gallery_frac=cfg.gallery_frac,
        min_images=cfg.min_images,
        seed=cfg.seed,
    )

    _, eval_tf = build_transforms(
        cfg.image_size,
        cfg.grayscale
    )

    gallery = IdentityImageDataset(
        split.gallery, eval_tf, cfg.grayscale
    )

    query = IdentityImageDataset(
        split.query, eval_tf, cfg.grayscale
    )

    # Reconstruct the trained model
    model = EmbeddingModel(
        backbone=cfg.backbone,
        embedding_dim=cfg.embedding_dim,
        pretrained=False,
        in_channels=1 if cfg.grayscale else 3
    )

    model.load_state_dict(checkpoint["model"])
    model.eval()

    # Generate embeddings without training
    zg = embed_all(model, gallery, "cpu")
    zq = embed_all(model, query, "cpu")

    print("Gallery embeddings:", tuple(zg.shape))
    print("Query embeddings:", tuple(zq.shape))

    # Cosine similarity
    sim = zq @ zg.T

    # Match the official evaluation procedure
    gallery_index = {
        path: i for i, path in enumerate(gallery.paths)
    }

    self_match = torch.zeros_like(
        sim, dtype=torch.bool
    )

    for q, path in enumerate(query.paths):
        if path in gallery_index:
            self_match[q, gallery_index[path]] = True

    sim[self_match] = -2

    order = sim.argsort(dim=1, descending=True)

    successes = []
    failures = []
    rows = []

    for q in range(len(query)):

        q_id = query.identities[q]

        ranked = order[q].tolist()

        hits = [
            gallery.identities[g] == q_id
            and not self_match[q, g].item()
            for g in ranked
        ]

        if not any(hits):
            continue

        first_correct_rank = hits.index(True) + 1

        top1 = ranked[0]

        correct = first_correct_rank == 1

        if correct:
            successes.append(q)
        else:
            failures.append(q)

        rows.append({
            "query_index": q,
            "query_path": str(query.paths[q]),
            "query_identity": q_id,
            "top1_path": str(gallery.paths[top1]),
            "top1_identity": gallery.identities[top1],
            "top1_similarity": sim[q, top1].item(),
            "first_correct_rank": first_correct_rank,
            "correct_at_1": correct,
            "correct_at_5": first_correct_rank <= 5,
        })

    df = pd.DataFrame(rows)

    recall1 = df["correct_at_1"].mean()
    recall5 = df["correct_at_5"].mean()

    print("Valid queries:", len(df))
    print("Successes:", len(successes))
    print("Failures:", len(failures))
    print(f"Recall@1: {recall1:.6f}")
    print(f"Recall@5: {recall5:.6f}")

    # Verify consistency with the saved official results
    with open(checkpoint_path.parent / "test.json") as f:
        expected = json.load(f)

    assert len(df) == expected["n_queries"]
    assert abs(recall1 - expected["recall@1"]) < 1e-6
    assert abs(recall5 - expected["recall@5"]) < 1e-6

    print("Recall consistency check: PASSED")

    # Save retrieval details
    output_dir = RESULTS / dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_dir / "retrieval.csv",
        index=False
    )

    df.loc[~df["correct_at_1"]].to_csv(
        output_dir / "failures.csv",
        index=False
    )

    # Select five successful queries from different identities
    selected = []
    seen = set()

    for q in successes:

        identity = query.identities[q]

        if identity not in seen:
            selected.append(q)
            seen.add(identity)

        if len(selected) == 5:
            break

    plot_examples(
        selected,
        gallery, query, order, sim,
        cfg.grayscale,
        f"{dataset.capitalize()} - Successful retrieval",
        FIGURES / f"{dataset}_successes.png"
    )

    # Visualize every top-1 failure
    plot_examples(
        failures,
        gallery, query, order, sim,
        cfg.grayscale,
        f"{dataset.capitalize()} - Retrieval failures",
        FIGURES / f"{dataset}_failures.png"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        required=True
    )

    args = parser.parse_args()

    torch.set_num_threads(4)

    FIGURES.mkdir(parents=True, exist_ok=True)

    analyze(args.checkpoint)


if __name__ == "__main__":
    main()
