# Implemtation of the Paper Learned Trajectory Embedding for Subspace Clustering

This repository contains the implementation and experiments building upon the paper:

**"Learned Trajectory Embedding for Subspace Clustering"**

by Lochman, Yaroslava and Olsson, Carl and Zach, Christopher

*Paper: [openaccess.thecvf.com/content/CVPR2024/papers/Lochman_Learned_Trajectory_Embedding_for_Subspace_Clustering_CVPR_2024_paper.pdf](https://openaccess.thecvf.com/content/CVPR2024/papers/Lochman_Learned_Trajectory_Embedding_for_Subspace_Clustering_CVPR_2024_paper.pdf)*
Hopkins dataset: 
Evaluation Complete with hierarchical clustering:
Mean Clustering Error: 12.19%
Median Clustering Error: 6.38% 
Mean NMI Score: 0.701
Mean ARI Score: 0.699
Evaluation Complete with kmeans clustering:
Mean Clustering Error: 14.13%
Median Clustering Error: 7.69% 
Mean NMI Score: 0.662
Mean ARI Score: 0.660

Evaluation Complete with spectral clustering:
Mean Clustering Error: 11.46%
Median Clustering Error: 4.70% 

Mean NMI Score: 0.696
Mean ARI Score: 0.695


run the wandb by calling main.py train --unsupervised 