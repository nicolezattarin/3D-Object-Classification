<p align="center">
  <img src="assets/cover.png" alt="Cover: the same armchair as a point cloud, as voxels and as a solid object" width="100%" />
</p>

# 3D Object Classification

How should a neural network see a 3D object? This project compares two representations, point clouds and voxel grids, on the task of recognizing the objects of the ModelNet40 dataset.

We test two approaches:

1. **Supervised.** Convolutional networks learn to classify the objects directly.
2. **Unsupervised.** An autoencoder learns a compact code for each object, and a simple classifier works on the codes.

The [paper](Data%20structure-oriented%20learning%20strategies%20for%203D%20Objects%20classification.pdf) contains the full discussion.

<p align="center">
  <img src="imgs/nets/pipeline.png" alt="Pipeline of the project" width="1000" />
</p>

## Results

| Approach | Model | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Supervised | Point cloud | 0.82 | 0.71 | 0.72 | 0.71 |
| Supervised | Voxel | **0.84** | 0.73 | 0.74 | 0.72 |
| Supervised | Voxel with residual blocks | 0.83 | 0.72 | 0.75 | 0.71 |
| Unsupervised | Point cloud autoencoder + SVM | 0.82 | **0.74** | **0.76** | **0.74** |
| Unsupervised | Point cloud autoencoder + feedforward network | 0.79 | 0.71 | 0.74 | 0.71 |
| Unsupervised | Voxel autoencoder + SVM | 0.67 | 0.53 | 0.58 | 0.53 |

- Point clouds describe the objects more accurately, but they do not give better results unless a lot of memory is available.
- A simple SVM on the codes of the point cloud autoencoder performs as well as the supervised networks. The codes could also be used to compress the data.
- The voxel autoencoder does much worse, probably because the voxel grid does not describe the shape well enough.

## Dataset

[ModelNet40](https://modelnet.cs.princeton.edu/) [1] contains 12,311 3D models in 40 categories.

<p align="center">
  <img src="imgs/meshes/plant.png" alt="Plant" width="100" />
  <img src="imgs/meshes/bottle.png" alt="Bottle" width="80" />
  <img src="imgs/meshes/car_2.png" alt="Car" width="180" />
  <img src="imgs/meshes/stairs.png" alt="Stairs" width="180" />
</p>

### Convert the models to voxels

The models are `.off` files. We turn them into voxel grids with binvox [3, 4]:

```bash
cd binvox_utils
chmod +x binvox
python off2binvox.py --data_root <path to ModelNet40>
```

The `binvox` program in this folder is compiled for macOS. For other systems, download it from the [binvox website](https://www.patrickmin.com/binvox/).

## Supervised models

**PointNet** [5] works directly on the points:

<p align="center">
  <img src="imgs/nets/pnet.png" alt="PointNet architecture" width="1000" />
</p>

**VoxNet** applies 3D convolutions to the voxel grid. We also test a version with residual blocks.

<p align="center">
  <img src="imgs/nets/vnet.png" alt="VoxNet architecture" width="1000" />
</p>

To train a model, choose `pointnet`, `voxnet` or `res_voxnet`:

```bash
python train.py --model_name voxnet
```

## Autoencoders

The code is in [`autoencoder_strategy`](autoencoder_strategy).

**Point cloud autoencoder.** Its architecture is inspired by FoldingNet [6]. The codes it learns are the input of an SVM or of a small feedforward network. The figure shows the codes of ModelNet40, reduced to two dimensions with t-SNE:

<p align="center">
  <img src="imgs/tsne_foldingnet.png" alt="t-SNE of the codes learned by the point cloud autoencoder" width="400" />
</p>

**Voxel autoencoder.** This is a simple 3D convolutional network, with the same architecture as VoxNet.

## References

1. Z. Wu, S. Song, A. Khosla, F. Yu, L. Zhang, X. Tang and J. Xiao. *3D ShapeNets: A Deep Representation for Volumetric Shapes*. CVPR 2015.
2. Q.-Y. Zhou, J. Park and V. Koltun. *Open3D: A Modern Library for 3D Data Processing*. arXiv:1801.09847, 2018.
3. P. Min. [*binvox*](https://www.patrickmin.com/binvox/), 2004-2019.
4. F. S. Nooruddin and G. Turk. *Simplification and Repair of Polygonal Models Using Volumetric Techniques*. IEEE Transactions on Visualization and Computer Graphics, 9(2), 191-205, 2003.
5. C. R. Qi, H. Su, K. Mo and L. J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*. arXiv:1612.00593, 2016.
6. Y. Yang, C. Feng, Y. Shen and D. Tian. *FoldingNet: Point Cloud Auto-encoder via Deep Grid Deformation*. CVPR 2018.

The project was also inspired by [PointNet++](https://github.com/charlesq34/pointnet2).

## License

Released under the [MIT License](LICENSE).
