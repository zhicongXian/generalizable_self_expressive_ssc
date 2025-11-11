from datetime import datetime
import os
import copy

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F
from torch.optim.lr_scheduler import ExponentialLR
from tqdm import tqdm
import wandb
from torch_utils import *

from models.trajectory_embedder import VelocityTrajectoryEmbeddingModel, VelocityTrajectorySeparateEmbeddingModel, VelocityTrajectoryCombinedEmbeddingModel
from losses import (
    L_FeatDiff,
    L_InfoNCE,
    L_Residual,
    L_orthogonal,
    L_InfoNCE_unsupervised,
)
from datasets import load_dataset, get_train_val_loaders
from augmentations import randomly_augment_seq
from inference_with_velocity_improved import evaluate_model_performance


def train_model_unsupervised(config, model_save_path="./out/models/"):
    metrics_to_log = {
        "total_loss": 0,
        "infonce_loss": 0,
        "residual_loss": 0,
        "feat_diff_loss": 0,
        f"mean_clustering_error": 0,
    }

    main_dataset = load_dataset(config["train_data"])
    main_train_loader, main_val_loader = get_train_val_loaders(
        main_dataset,
        val_split_size=config["validation_split"],
        strict_sequence_train_val_split=config["strict_sequence_train_val_split"],
        include_partial_sequences_train=config["include_partial_sequences_train"],
        include_partial_sequences_val=config["include_partial_sequences_val"],
    )
    additional_val_loader = None
    if config["additional_val_data"]:
        metrics_to_log.update(
            {f"{str.lower(config['additional_val_data'])}_mean_clustering_error": 0}
        )
        additional_val_dataset = load_dataset(config["additional_val_data"])
        additional_val_loader = DataLoader(
            additional_val_dataset, batch_size=config["batch_size"], shuffle=True
        )

    device = torch.device(config["device"])

    model = VelocityTrajectoryCombinedEmbeddingModel()# VelocityTrajectorySeparateEmbeddingModel() #VelocityTrajectoryEmbeddingModel()
    model = model.to(device)

    optimizer_stage1 = optim.Adam(
        model.feature_extractor.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    optimizer_stage2 = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler_stage1 = ExponentialLR(optimizer_stage1, gamma=config["scheduler_gamma"])
    scheduler_stage2 = ExponentialLR(optimizer_stage2, gamma=config["scheduler_gamma"])

    torch.backends.cudnn.benchmark = True

    pretrained_model = pretraining_loop(
        config=config,
        model=model,
        train_loader=main_train_loader,
        device=device,
        optimizer=optimizer_stage1,
        scheduler=scheduler_stage1,
    )

    pretrained_model = pretrained_model.to(device)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    if wandb.run:
        wandb_id = wandb.run.id
    else:
        wandb_id = 0
    model_name = f"{config['model_name']}-{timestamp}-{wandb_id}.pth"

    # save pretrained model:
    # model_save_path = os.path.join(model_save_path, "pretrain_"+model_name)
    # torch.save(pretrained_model.state_dict(), model_save_path)
    # print(f"Saved the pretrained model model to {model_save_path}.")


    model_name = model_name#f"{config['model_name']}-{timestamp}-{wandb_id}.pth"
    if config["full_epochs"] > 0:
        fully_trained_model = full_training_loop(
            config=config,
            model=pretrained_model,
            train_loader=main_train_loader,
            val_loader=main_val_loader,
            additional_val_loader=additional_val_loader,
            device=device,
            optimizer=optimizer_stage2,
            scheduler=scheduler_stage2,
            metrics=metrics_to_log,
            model_name=model_name,
        )
    else:
        fully_trained_model = pretrained_model

    evaluate_model_performance(
        fully_trained_model,
        main_val_loader,
        config["train_data"],
        generate_video=config["generate_video_from_last_val_run"],
        model_name=model_name,
    )

    model_save_path = os.path.join(model_save_path, model_name)
    torch.save(fully_trained_model.state_dict(), model_save_path)
    print(f"Saved the model to {model_save_path}.")

    return fully_trained_model


def pretraining_loop(config, model, train_loader, device, optimizer, scheduler):
    for epoch in tqdm(range(config["pretraining_epochs"]), desc="Pretraining Model"):
        model = model.to(device)
        epoch_loss_stage1 = 0.0
        num_seq_processed = 0
        model.feature_extractor.train()
        model.subspace_estimator.eval()
        with torch.autograd.set_detect_anomaly(True):
            for batch_data in train_loader:
                seq = batch_data["trajectories"].to(device).squeeze(0)
                seq_aug1 = randomly_augment_seq(seq, config=config)
                seq_aug2 = randomly_augment_seq(seq, config=config)

                optimizer.zero_grad()
                seq_aug1_v = compute_v_features(seq_aug1)
                seq_aug2_v = compute_v_features(seq_aug2)
                seq_aug1_permuted = seq_aug1.permute(0, 2, 1)
                seq_aug2_permuted = seq_aug2.permute(0, 2, 1)

                f1 = model.feature_extractor(seq_aug1_permuted, seq_aug1_v)
                f2 = model.feature_extractor(seq_aug2_permuted,seq_aug2_v)

                loss = L_InfoNCE_unsupervised(f1, f2)
                loss.backward()
                optimizer.step()
                epoch_loss_stage1 += loss.item()
                num_seq_processed += 1

        scheduler.step()

        avg_loss = (
            epoch_loss_stage1 / num_seq_processed if num_seq_processed > 0 else 0.0
        )

        print(
            f"Pretraining Epoch {epoch + 1}/{config['pretraining_epochs']}, Avg Loss: {avg_loss:.4f}"
        )

    return model


def full_training_loop(
    config,
    model,
    train_loader,
    val_loader,
    additional_val_loader,
    device,
    optimizer,
    scheduler,
    metrics,
    model_name,
):
    best_model_weights = None
    best_mean_clustering_error = 1  # 1 represents 100% mean clustering error
    previous_mean_clustering_error = 1

    validation_frequency = config["validation_frequency"]

    for epoch in tqdm(range(config["full_epochs"]), desc="Training Full Model"):
        model.train()
        model = model.to(device)
        epoch_loss_stage2 = 0.0
        num_seq_processed = 0
        w_info_sum = 0.0
        w_res_sum = 0.0
        w_feat_sum = 0.0
        w_ortho_sum = 0.0
        for batch_data in train_loader:
            seq = batch_data["trajectories"].to(device).squeeze(0)  # (P, F, 2)
            seq_t = batch_data["times"].to(device).squeeze(0)  # (P, F)
            num_points = seq.shape[0]

            optimizer.zero_grad()
            seq_aug1 = randomly_augment_seq(seq, config=config)
            seq_aug2 = randomly_augment_seq(seq, config=config)
            seq_aug1_v = compute_v_features(seq_aug1)
            seq_aug2_v = compute_v_features(seq_aug2)
            # seq_aug1_permuted = seq_aug1.permute(0, 2, 1)
            # seq_aug2_permuted = seq_aug2.permute(0, 2, 1)
            f1, B1, h1,  out_trans1, out_r1 = model(seq_aug1,seq_aug1_v, seq_t)
            f2, B2, h2 , out_trans2, out_r2 = model(seq_aug2, seq_aug2_v, seq_t)

            B_flat1 = B1.view(num_points, -1)  # (P, 2F*rank)
            B_flat2 = B2.view(num_points, -1)  # (P, 2F*rank)
            #
            # Bv_flat1 = B1v.view(num_points, -1)
            # Bv_flat2 = B2v.view(num_points, -1)
            #
            f1_norm = F.normalize(f1, p=2, dim=1)
            B_flat1_norm = F.normalize(B_flat1, p=2, dim=1)
            # Bv_flat1_norm = F.normalize(Bv_flat1, p=2, dim=1)
            f2_norm = F.normalize(f2, p=2, dim=1)
            B_flat2_norm = F.normalize(B_flat2, p=2, dim=1)
            # Bv_flat2_norm = F.normalize(Bv_flat2, p=2, dim=1)
            #
            v1 = torch.cat((f1_norm, B_flat1_norm), dim=1)
            v2 = torch.cat((f2_norm, B_flat2_norm), dim=1)

            x_reconstructed1 = reconstruct_x(seq_aug1, B1[:, :seq_t.shape[1] * 2])  # (P, F, 2)
            # x_reconstructed1 of shape [batch_sz, seq_length,2]
            x_reconstructed2 = reconstruct_x(seq_aug2, B2[:,:seq_t.shape[1]*2])  # (P, F, 2)
            x_reconstructed_permuted2 = x_reconstructed2.permute(0, 2, 1)
            # v_reconstructed2 = compute_v_features(out_2)
            loss_residual = L_Residual(
                x_original=seq_aug2, x_reconstructed=x_reconstructed2
            )
            out_p2 = compute_new_reconstructed_x_from_v(x_reconstructed2, out_trans2, out_r2)
            loss_residual = loss_residual + L_Residual(
                x_original=seq_aug2[:,1:], x_reconstructed=out_p2
            )
            # seq_aug of shape [bs, seq_length, 2]
            loss_residual = loss_residual +  L_Residual(
                x_original=seq_aug1, x_reconstructed=x_reconstructed1
            )
            out_p1 = compute_new_reconstructed_x_from_v(x_reconstructed1, out_trans1, out_r1)
            loss_residual = loss_residual + L_Residual(
                x_original=seq_aug1[:,1:], x_reconstructed=out_p1
            )
            # # getting the velocity loss:

              # (P, F, 2)
            if epoch >= config["warm_up_epochs"]:
                xv_reconstructed2 = reconstruct_xv(x_reconstructed2, torch.cat((out_trans2, out_r2), dim=-1),
                                                   B2[:, seq_t.shape[1] * 2:])
                loss_residual = loss_residual + L_Residual(
                    x_original=seq_aug2[:, 1:], x_reconstructed=xv_reconstructed2
                )
                xv_reconstructed1 = reconstruct_xv(x_reconstructed1, torch.cat((out_trans1, out_r1), dim=-1),
                                                   B1[:, seq_t.shape[1] * 2:])
                loss_residual = loss_residual + L_Residual(
                    x_original=seq_aug1[:, 1:], x_reconstructed=xv_reconstructed1
                )

            # v_reconstructed_permuted2 = v_reconstructed2.permute(0, 2, 1)
            # loss_residual =loss_residual + L_Residual(
            #     x_original=compute_v_features(seq_aug2).permute(0,2,1), x_reconstructed=v_reconstructed_permuted2
            # )
            #
            f_reconstructed2 = model.feature_extractor(x_reconstructed_permuted2, seq_aug2_v)
            loss_infoNCE = L_InfoNCE_unsupervised(v1, v2)
            # loss_infoNCE = L_InfoNCE_unsupervised(f1, f2)

            loss_featdiff = L_FeatDiff(f_original=f1, f_reconstructed=f_reconstructed2)

            loss_ortho = 0 # 0.5 * L_orthogonal(h_t1) + 0.5 * L_orthogonal(h_t2)

            w_info = config["w_info"]
            w_res = config["w_res"]
            w_feat = config["w_feat"]
            w_ortho = config["w_ortho"]

            w_info_sum += w_info * loss_infoNCE
            w_res_sum += w_res * loss_residual
            w_feat_sum += w_feat * loss_featdiff
            w_ortho_sum += 0 # w_ortho * loss_ortho

            total_loss = (
                w_info * loss_infoNCE
                + w_res * loss_residual
                + w_feat * loss_featdiff
                + w_ortho * loss_ortho
            )
            total_loss.backward()
            optimizer.step()
            epoch_loss_stage2 += total_loss.item()
            num_seq_processed += 1

        scheduler.step()

        metrics["total_loss"] = epoch_loss_stage2 / num_seq_processed
        metrics["infonce_loss"] = w_info_sum / num_seq_processed
        metrics["residual_loss"] = w_res_sum / num_seq_processed
        metrics["feat_diff_loss"] = w_feat_sum / num_seq_processed
        metrics["ortho_loss"] = w_ortho_sum / num_seq_processed

        should_validate = (epoch + 1) % validation_frequency == 0 or (
            epoch + 1
        ) == config["full_epochs"]

        if should_validate:
            metrics["mean_clustering_error"] = evaluate_model_performance(
                model, val_loader, config["train_data"], model_name=model_name
            )
            if additional_val_loader:
                metrics[
                    f"{str.lower(config['additional_val_data'])}_mean_clustering_error"
                ] = evaluate_model_performance(
                    model, additional_val_loader, config["additional_val_data"]
                )

            if metrics["mean_clustering_error"] < best_mean_clustering_error:
                best_model_weights = copy.deepcopy(model.state_dict())
                best_mean_clustering_error = metrics["mean_clustering_error"]
                previous_mean_clustering_error = metrics["mean_clustering_error"]
            model_save_path= "./out/models/"
            model_save_path = os.path.join(model_save_path, model_name)
            torch.save(model.state_dict(), model_save_path)
            print(f"Saved the temporary model model to {model_save_path}.")
        else:
            metrics["mean_clustering_error"] = previous_mean_clustering_error
            if additional_val_loader:
                metrics[
                    f"{str.lower(config['additional_val_data'])}_mean_clustering_error"
                ] = 0.0

        if wandb.run:
            wandb.log(metrics, step=epoch + 1)

        print(
            f"Full Training Epoch {epoch + 1}/{config['full_epochs']}, Avg Loss: {metrics['total_loss']:.4f}"
        )
        print(
            f"Epoch {epoch + 1}/{config['full_epochs']}: InfoNCE Loss: {metrics['infonce_loss']:.4f}, Res Loss: {metrics['residual_loss']:.4f}, Feat Loss: {metrics['feat_diff_loss']:.4f}, Ortho Loss: {metrics['ortho_loss']:.4f}"
        )

        if should_validate:
            print(
                f"Validation, Mean Clustering Error: {metrics['mean_clustering_error']:.4f}"
            )

    model.load_state_dict(best_model_weights)
    return model


def reconstruct_x(x_original, B_estimated):
    with torch.no_grad():
        try:
            batch_size, seq_len, _ = x_original.shape
            x_flattend = x_original.reshape(batch_size, 2 * seq_len, 1)
            solution = torch.linalg.lstsq(B_estimated, x_flattend)
            c = solution.solution

            x_reconst_flat = torch.bmm(B_estimated, c)
            x_reconst = x_reconst_flat.reshape(batch_size, seq_len, 2)
        except Exception as e:
            print(f"Error occurred in x reconstruction: {e}")
    return x_reconst

def compute_v_features(x):
    x_diff = x
    x_diff = F.normalize(x_diff, p=2, dim=-1)  # x_diff/(torch.norm(x_diff, p=2, dim=-1, keepdim=True) + 1e-8)
    one_vec = torch.ones(list(x_diff.shape[:2]) + [1], device=x_diff.device)
    x_diff = torch.cat((x_diff, one_vec), dim=-1)
    x_diff_1 = x_diff[:, :-1].clone()
    x_diff_2 = x_diff[:, 1:].clone()
    v = x_diff_2 - x_diff_1

    # x_diff1_permute = x_diff_1.reshape(-1, x_diff.shape[-1])
    # x_diff2_permute = x_diff_2.reshape(-1, x_diff.shape[-1])
    # # 2. calculate cross product layers
    #
    # axis_vec = torch.cross(x_diff1_permute, x_diff2_permute, dim=1)
    # axis_vec = axis_vec.reshape(x_diff_1.size())
    # axis_vec = axis_vec / (torch.norm(axis_vec, dim=-1, p=2, keepdim=True) + 1e-8)  # [batch_size, nb_points, 2]
    #
    # w = torch.sum(x_diff_1 * x_diff_2, -1).unsqueeze(-1)  # torch.bmm(x_diff_1, x_diff_2) # [batch_size, nb_points, 1]
    #
    # cos_w_2 = torch.sqrt((1 + w) / 2 + 1e-8)
    # sin_w_2 = torch.sqrt(abs((1 - w) / 2) + 1e-8)
    # x_in = torch.concatenate([cos_w_2, axis_vec * sin_w_2], dim=-1)  # [batch_size, nb_points, 4]
    return v

def compute_new_reconstructed_x_from_v(x_reconstructed, v_trans, v_rotate):
    # x_reconstructed of shape [batch_sz, seq_length, 2]
    out_r_mat = compute_rotation_matrix_from_ortho6d(v_rotate.reshape(-1, 6))
    # out_r_mat = out_r_mat.reshape(out_rotation.shape[0],out_rotation.shape[1],3,3)
    one_vec = torch.ones(list(x_reconstructed.shape[:2]) + [1], device=x_reconstructed.device)
    x_permuted_affine = torch.cat((x_reconstructed, one_vec), dim=-1)
    out_p = x_reconstructed + v_trans + torch.bmm(out_r_mat, x_permuted_affine.reshape(-1, 3).unsqueeze(-1)).reshape(
        x_reconstructed.shape[0], x_reconstructed.shape[1], -1)[..., :2]
    return out_p[:,1:]

def reconstruct_xv(x_reconstructed, v_original, B_estimated):
    with torch.no_grad():
        try:
            # v_original = compute_v_features(v_original) # torch.diff(x_original, dim=1)
            batch_size, seq_len, nb_channel = v_original.shape
            x_flattend = v_original.reshape(batch_size, nb_channel* seq_len, 1)
            solution = torch.linalg.lstsq(B_estimated, x_flattend)
            c = solution.solution

            v_reconst_flat = torch.bmm(B_estimated, c)
            v_reconst = v_reconst_flat.reshape(batch_size, seq_len, nb_channel)

            # add the last transformations:
            v_trans = v_reconst[...,:2]
            v_rotation = v_reconst[...,2:]
            out_r_mat = compute_rotation_matrix_from_ortho6d(v_rotation.reshape(-1, v_rotation.shape[-1]))
            one_vec = torch.ones(list(x_reconstructed.shape[:2]) + [1], device=x_reconstructed.device)
            x_reconstructed_affine = torch.cat((x_reconstructed, one_vec), dim=-1)
            out_p = x_reconstructed + v_trans + torch.bmm(out_r_mat, x_reconstructed_affine.reshape(-1, 3).unsqueeze(-1)).reshape(x_reconstructed.shape[0],x_reconstructed.shape[1], -1)[..., :2]

        except Exception as e:
            print(f"Error occurred in v reconstruction: {e}")
    return out_p[:,1:]