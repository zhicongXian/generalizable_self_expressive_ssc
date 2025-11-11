import os

import torch
import torch.nn.functional as F
from models.trajectory_embedder import VelocityTrajectoryEmbeddingModel, TrajectoryEmbeddingModel, VelocityTrajectorySeparateEmbeddingModel
from datasets import load_dataset, get_train_val_loaders
from torch.utils.data import DataLoader
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics.cluster import contingency_matrix
from sklearn.metrics import normalized_mutual_info_score, adjusted_mutual_info_score
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import train_test_split
import numpy as np
import cv2
from datasets import KT3DMoSeg

def compute_v_features(x):
    x_diff = x
    x_diff = F.normalize(x_diff, p=2, dim=-1)  # x_diff/(torch.norm(x_diff, p=2, dim=-1, keepdim=True) + 1e-8)
    one_vec = torch.ones(list(x_diff.shape[:2]) + [1], device=x_diff.device)
    x_diff = torch.cat((x_diff, one_vec), dim=-1)
    x_diff_1 = x_diff[:, :-1].clone()
    x_diff_2 = x_diff[:, 1:].clone()

    x_diff1_permute = x_diff_1.reshape(-1, x_diff.shape[-1])
    x_diff2_permute = x_diff_2.reshape(-1, x_diff.shape[-1])
    # 2. calculate cross product layers

    axis_vec = torch.cross(x_diff1_permute, x_diff2_permute, dim=1)
    axis_vec = axis_vec.reshape(x_diff_1.size())
    axis_vec = axis_vec / (torch.norm(axis_vec, dim=-1, p=2, keepdim=True) + 1e-8)  # [batch_size, nb_points, 2]

    w = torch.sum(x_diff_1 * x_diff_2, -1).unsqueeze(-1)  # torch.bmm(x_diff_1, x_diff_2) # [batch_size, nb_points, 1]

    cos_w_2 = torch.sqrt((1 + w) / 2 + 1e-8)
    sin_w_2 = torch.sqrt(abs((1 - w) / 2) + 1e-8)
    x_in = torch.concatenate([cos_w_2, axis_vec * sin_w_2], dim=-1)  # [batch_size, nb_points, 4]
    return x_in

def load_model(load_path="model_supervised.pth"):
    model = VelocityTrajectoryEmbeddingModel()

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(load_path, map_location=target_device)

    model.load_state_dict(state_dict, strict=True)
    print("Model weights loaded successfully.")
    model.to(target_device)
    model.eval()
    return model

def load_model_separate_layer(load_path="model_supervised.pth"):
    model = VelocityTrajectorySeparateEmbeddingModel()

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(load_path, map_location=target_device)

    model.load_state_dict(state_dict, strict=True)
    print("Model weights loaded successfully.")
    model.to(target_device)
    model.eval()
    return model

def load_original_model(load_path="model_supervised.pth"):
    model = TrajectoryEmbeddingModel(include_transformer_encdoder=True)

    target_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(load_path, map_location=target_device)

    model.load_state_dict(state_dict, strict=True)
    print("Model weights loaded successfully.")
    model.to(target_device)
    model.eval()
    return model



def calculate_clustering_error(labels_true, labels_pred):
    """Hungarian algorithm for best matching"""
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)

    cm = contingency_matrix(labels_true, labels_pred)

    row_ind, col_ind = linear_sum_assignment(-cm)
    correctly_assigned_count = cm[row_ind, col_ind].sum()
    total_points = np.sum(cm)
    if total_points == 0:
        return 0.0
    accuracy = correctly_assigned_count / total_points
    error_rate = 1.0 - accuracy
    return error_rate


def cluster_unprocessed_trajectories(data, cluster_algo_name="hierarchical"):
    individual_error_rates = []

    nmi_scores = []
    ari_scores = []
    for sequence in data:
        seq = sequence["trajectories"].squeeze(0)

        seq_labels_gt = sequence["labels"].squeeze(0)
        k_field = sequence["num_clusters"]
        k = k_field.item() if torch.is_tensor(k_field) else int(k_field)
        seq = seq.reshape(seq.shape[0], -1)

        predicted_labels = None
        if cluster_algo_name == "hierarchical":
            clusters = AgglomerativeClustering(
                n_clusters=k, linkage="ward", compute_distances=False
            )
            predicted_labels = clusters.fit_predict(seq)
        elif cluster_algo_name == "kmeans":
            clusters = KMeans(n_clusters=k, random_state=0, n_init=10)
            predicted_labels = clusters.fit_predict(seq)
        elif cluster_algo_name == "spectral":
            clusters = SpectralClustering(
                n_clusters=k, random_state=0, affinity="rbf", n_neighbors=20
            )
            predicted_labels = clusters.fit_predict(seq)
        else:
            print(f"Error: Unknown clustering algorithm '{cluster_algo_name}'")
            continue

        nmi = normalized_mutual_info_score(seq_labels_gt, predicted_labels)
        ari = adjusted_mutual_info_score(seq_labels_gt, predicted_labels)
        nmi_scores.append(nmi)
        ari_scores.append(ari)

        error_rate = calculate_clustering_error(seq_labels_gt.numpy(), predicted_labels)
        individual_error_rates.append(error_rate)

    mean_error_rate = sum(individual_error_rates) / len(individual_error_rates)
    median_error_rate = np.median(individual_error_rates)
    mean_nmi = sum(nmi_scores) / len(nmi_scores)
    mean_ari = sum(ari_scores) / len(ari_scores)
    print(f"Evaluation Complete with {cluster_algo_name} clustering:")
    print(f"Mean Clustering Error: {mean_error_rate * 100:.2f}%")
    print(f"Median Clustering Error: {median_error_rate * 100:.2f}%")
    print(f"Mean NMI Score: {mean_nmi:.3f}")
    print(f"Mean ARI Score: {mean_ari:.3f}\n")

    return mean_error_rate


def compare_all_clustering_methods_unprocessed():
    data = load_dataset("hopkins155")
    algorithms = ["hierarchical", "kmeans", "spectral"]
    for algorithm in algorithms:
        cluster_unprocessed_trajectories(data, algorithm)


def evaluate_model_performance(
    model,
    data,
    dataset_name,
    generate_video=False,
    cluster_algo_name="hierarchical",
    model_name=None,
    device_str="cuda",
):
    individual_error_rates = []
    if isinstance(device_str, torch.device):
        target_device = device_str
    else:
        target_device = torch.device(device_str)
    nmi_scores = []
    ari_scores = []
    model.to(target_device)
    model.eval()
    with torch.no_grad():
        for sequence in data:
            seq_x = sequence["trajectories"].to(target_device).squeeze(0)
            seq_t = sequence["times"].to(target_device).squeeze(0)
            seq_v = compute_v_features(seq_x)
            seq_labels_gt = sequence["labels"].squeeze(0)
            k_field = sequence["num_clusters"]
            k = k_field.item() if torch.is_tensor(k_field) else int(k_field)
            seq_name = sequence["seq_name"][0]

            f, B, ht, Bv,ht_v = model(seq_x,seq_v, seq_t)
            B_flat = B.view(B.size(0), -1)
            Bv_flat = B.view(B.size(0), -1)
            f_norm = F.normalize(f, p=2, dim=1)
            B_flat_norm = F.normalize(B_flat, p=2, dim=1)
            Bv_flat_norm = F.normalize(Bv_flat, p=2, dim=1)
            ht_norm = F.normalize(ht, p=2, dim=-1).reshape(ht.shape[0], -1)
            ht_v_norm = F.normalize(ht_v, p=2, dim=-1).reshape(ht.shape[0], -1)
            v = torch.cat((f_norm, B_flat_norm, ht_norm, Bv_flat_norm, ht_v_norm), dim=1).cpu().numpy()
            f = f.cpu().numpy()
            v = f
            predicted_labels = None
            if cluster_algo_name == "hierarchical":
                clusters = AgglomerativeClustering(
                    n_clusters=k, linkage="ward", compute_distances=False
                )
                predicted_labels = clusters.fit_predict(v)
            elif cluster_algo_name == "kmeans":
                clusters = KMeans(n_clusters=k, random_state=0, n_init=10)
                predicted_labels = clusters.fit_predict(v)
            elif cluster_algo_name == "spectral":
                # tested options: 'rbf', 'nearest_neighbor'; possibly worth experminenting with different hyp. params here
                clusters = SpectralClustering(
                    n_clusters=k, random_state=0, affinity="rbf", n_neighbors=20
                )
                predicted_labels = clusters.fit_predict(v)
            else:
                print(f"Error: Unknown clustering algorithm '{cluster_algo_name}'")
                continue

            if generate_video and sequence["seq_type"][0] == "full":
                seq_unnormalized = sequence["unnormalized_trajectories"]
                generate_cluster_video(
                    labels_pred=predicted_labels,
                    labels_true=seq_labels_gt,
                    sequences_unnormalized=seq_unnormalized,
                    dataset_name=dataset_name,
                    seq_name=seq_name,
                    model_name=model_name,
                )

            nmi = normalized_mutual_info_score(seq_labels_gt, predicted_labels)
            ari = adjusted_mutual_info_score(seq_labels_gt, predicted_labels)
            nmi_scores.append(nmi)
            ari_scores.append(ari)

            error_rate = calculate_clustering_error(
                seq_labels_gt.numpy(), predicted_labels
            )
            individual_error_rates.append(error_rate)

    mean_error_rate = sum(individual_error_rates) / len(individual_error_rates)
    median_error_rate = np.median(individual_error_rates)
    mean_nmi = sum(nmi_scores) / len(nmi_scores)
    mean_ari = sum(ari_scores) / len(ari_scores)
    print(f"Evaluation Complete with {cluster_algo_name} clustering:")
    print(f"Mean Clustering Error: {mean_error_rate * 100:.2f}%")
    print(f"Median Clustering Error: {median_error_rate * 100:.2f}%")
    print(f"Mean NMI Score: {mean_nmi:.3f}")
    print(f"Mean ARI Score: {mean_ari:.3f}\n")

    return mean_error_rate


def compare_all_clustering_methods(model, data):
    algorithms = ["hierarchical", "kmeans", "spectral"]
    for algorithm in algorithms:
        evaluate_model_performance(model, data, algorithm)


def generate_cluster_video(
    labels_pred, labels_true, sequences_unnormalized, dataset_name, seq_name, model_name
):
    in_video_path = f"data/{dataset_name}/{seq_name}/{seq_name}.avi"
    out_video_directory = f"data/{dataset_name}/{seq_name}/out/"
    if not os.path.exists(out_video_directory):
        os.makedirs(out_video_directory)

    if not model_name:
        model_name = "video_out"
    out_video_path = f"{out_video_directory}/{model_name}_{seq_name}.avi"

    cap = cv2.VideoCapture(in_video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (frame_width, frame_height))

    frame_number = 0

    cluster_colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (0, 255, 255),
    ]

    labels_true = np.array(labels_true)
    unique_true_labels = np.unique(labels_true)
    unique_pred_labels = np.unique(labels_pred)

    cm = contingency_matrix(labels_true, labels_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)

    max_pred_label = np.max(unique_pred_labels)
    lookup_table = np.full(max_pred_label + 1, fill_value=-1, dtype=int)

    for true_row_idx, pred_col_idx in zip(row_ind, col_ind):
        original_pred_label = unique_pred_labels[pred_col_idx]
        target_true_label = unique_true_labels[true_row_idx]

        lookup_table[original_pred_label] = target_true_label

    labels_pred_new = lookup_table[labels_pred]

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number >= sequences_unnormalized.shape[2]:
            out.write(frame)
            frame_number += 1
            continue

        points_to_draw = sequences_unnormalized[0].permute(1, 0, 2)[frame_number]

        for i, point in enumerate(points_to_draw):
            x, y = int(point[0]), int(point[1])

            label_pred = labels_pred_new[i]
            label_true = labels_true[i]

            is_correct = label_pred == label_true

            color = cluster_colors[label_pred]

            if is_correct:
                cv2.circle(frame, (x, y), radius=3, color=color, thickness=-1)
            else:
                line_length = 3
                cv2.line(
                    frame,
                    (x - line_length, y - line_length),
                    (x + line_length, y + line_length),
                    color=color,
                    thickness=1,
                )
                cv2.line(
                    frame,
                    (x - line_length, y + line_length),
                    (x + line_length, y - line_length),
                    color=color,
                    thickness=1,
                )

        out.write(frame)
        frame_number += 1

    print(f"Processing complete. Video saved to {out_video_path}")
    cap.release()
    out.release()
    cv2.destroyAllWindows()


def perform_inference(model_name: str, config):
    dataset_name = config["train_data"]
    if not model_name.endswith(".pth"):
        model_name += ".pth"

    load_path = f"out/models/{model_name}"
    dataset = load_dataset(dataset_name=dataset_name)
    train_loader, val_loader = get_train_val_loaders(
        dataset=dataset,
        strict_sequence_train_val_split=config["strict_sequence_train_val_split"],
        val_split_size=config["validation_split"],
        include_partial_sequences_train=config["include_partial_sequences_train"],
        include_partial_sequences_val="include_partial_sequences_val",
    )
    model = load_model(load_path=load_path)
    error_rate = evaluate_model_performance(
        model,
        val_loader,
        dataset_name=dataset_name,
        generate_video=True,
        model_name=model_name,
    )

def load_trajectory_data():
    dataset = KT3DMoSeg("./data/KT3DMoSeg/")
    loaded_data = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
        pin_memory=True,
    )
    return loaded_data


def main():
    model = load_model_separate_layer("out/models/model_kt3dmoseg_separate-20251030T110349-0.pth")
    data = load_trajectory_data()
    error_rate = compare_all_clustering_methods(model, data)


if __name__ == '__main__':
    main()