import os.path as osp

import cv2
import numpy as np

from .logging_config import logger
from .tools import mkdir_if_missing

__all__ = ["visualize_ranked_results"]

GRID_SPACING = 10
QUERY_EXTRA_SPACING = 90
BW = 5  # border width
GREEN = (0, 255, 0)
RED = (0, 0, 255)


def visualize_ranked_results(distmat, dataset, width=128, height=256, save_dir="", topk=10):
    """Visualizes ranked results.

    The top-k ranks of each query are plotted in a single figure.

    Args:
        distmat (numpy.ndarray): distance matrix of shape (num_query, num_gallery).
        dataset (tuple): a 2-tuple containing (query, gallery), each of which contains
            tuples of (img_path, pid, camid, dsetid).
        width (int, optional): resized image width. Default is 128.
        height (int, optional): resized image height. Default is 256.
        save_dir (str): directory to save output images.
        topk (int, optional): denoting top-k images in the rank list to be visualized.
            Default is 10.
    """
    num_q, num_g = distmat.shape
    mkdir_if_missing(save_dir)

    logger.info("# query: %s\n# gallery %s", num_q, num_g)
    logger.info("Visualizing top-%s ranks ...", topk)

    query, gallery = dataset
    if num_q != len(query):
        raise ValueError("num_q must match the number of query samples")
    if num_g != len(gallery):
        raise ValueError("num_g must match the number of gallery samples")

    indices = np.argsort(distmat, axis=1)

    for q_idx in range(num_q):
        qimg_path, qpid, qcamid = query[q_idx][:3]

        qimg = cv2.imread(qimg_path)
        qimg = cv2.resize(qimg, (width, height))
        qimg = cv2.copyMakeBorder(qimg, BW, BW, BW, BW, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        # resize twice to ensure that the border width is consistent across images
        qimg = cv2.resize(qimg, (width, height))
        num_cols = topk + 1
        grid_img = 255 * np.ones(
            (height, num_cols * width + topk * GRID_SPACING + QUERY_EXTRA_SPACING, 3), dtype=np.uint8
        )
        grid_img[:, :width, :] = qimg

        rank_idx = 1
        for g_idx in indices[q_idx, :]:
            gimg_path, gpid, gcamid = gallery[g_idx][:3]
            invalid = (qpid == gpid) & (qcamid == gcamid)

            if not invalid:
                matched = gpid == qpid
                border_color = GREEN if matched else RED
                gimg = cv2.imread(gimg_path)
                gimg = cv2.resize(gimg, (width, height))
                gimg = cv2.copyMakeBorder(gimg, BW, BW, BW, BW, cv2.BORDER_CONSTANT, value=border_color)
                gimg = cv2.resize(gimg, (width, height))
                start = rank_idx * width + rank_idx * GRID_SPACING + QUERY_EXTRA_SPACING
                end = (rank_idx + 1) * width + rank_idx * GRID_SPACING + QUERY_EXTRA_SPACING
                grid_img[:, start:end, :] = gimg

                rank_idx += 1
                if rank_idx > topk:
                    break

        imname = osp.basename(osp.splitext(qimg_path)[0])
        cv2.imwrite(osp.join(save_dir, imname + ".jpg"), grid_img)

        if (q_idx + 1) % 100 == 0:
            logger.info("- done %s/%s", q_idx + 1, num_q)

    logger.info('Done. Images have been saved to "%s" ...', save_dir)
