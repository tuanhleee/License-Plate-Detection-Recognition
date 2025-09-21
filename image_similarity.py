from PIL import Image
from sentence_transformers import SentenceTransformer, util
from typing import List, Tuple


def cluster(
    root: str,
    images_list: List[str],
    sim_threshold: float,
    min_community_size: int,
    emb_batch_size: int,
    cluster_batch_size: int,
    size: int,
) -> Tuple[List[List[str]], List[str], List[str]]:
    """
    Cluster similar images using a CLIP model and cosine similarity.

    Args:
        root (str): Path to the image directory.
        images_list (List[str]): List of image file names (relative to root).
        sim_threshold (float): Similarity threshold (e.g., 0.95).
        min_community_size (int): Minimum number of images per cluster.
        emb_batch_size (int): Batch size for embedding.
        cluster_batch_size (int): Batch size for clustering.
        size (int): Resize images to this (size x size) before embedding.

    Returns:
        Tuple: (image_clusters, image_centroids, duplicate_images)
    """
    model = SentenceTransformer("clip-ViT-B-32")  

    print(f"image totals {len(images_list)}")

    
    images = []
    for filepath in images_list:
        full_path = root + filepath
        try:
            img = Image.open(full_path).convert("RGB").resize((size, size))
            images.append(img)
        except Exception as e:
            print(f"error open {filepath}: {e}")


    embeddings = model.encode(
        images,
        batch_size=emb_batch_size,
        convert_to_tensor=True,
        show_progress_bar=True,
    )

  
    clusters = util.community_detection(
        embeddings,
        threshold=sim_threshold,
        min_community_size=min_community_size,
        batch_size=cluster_batch_size,
    )

   
    image_clusters = [[images_list[i] for i in group] for group in clusters]
    image_centroids = [group[0] for group in image_clusters]
    duplicates = [img for img in images_list if img not in image_centroids]

    print(f"clusters : {len(image_clusters)}")
    print(f"centroids: {len(image_centroids)}")
    print(f"dup: {len(duplicates)}")

    return image_clusters, image_centroids, duplicates
