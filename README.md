# Awesome Gaussian Splatting [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

A curated list of open source projects, libraries, datasets and tools for **3D Gaussian Splatting (3DGS)** 🏔 — from the original Inria implementation to feed-forward reconstruction, large-scale and aerial capture, SLAM and robotics. This collection spans from simple educational demos to production-ready systems, with a special focus on **outdoor, aerial, geospatial and robotics** use cases for mountain environments. Maintained by [Alpen Robotics](https://alpenrobotics.com).

![Alpine Gaussian splats](./alpine-splats.jpg)

## Contents

- [📜 Foundational Papers and Reference Implementations](#foundational-papers-and-reference-implementations)
- [🧰 Training Frameworks and Libraries](#training-frameworks-and-libraries)
- [📷 Structure from Motion and Camera Poses](#structure-from-motion-and-camera-poses)
- [⚡ Pose-Free and Feed-Forward Reconstruction](#pose-free-and-feed-forward-reconstruction)
- [🏙 Large-Scale, Urban and Outdoor Scenes](#large-scale-urban-and-outdoor-scenes)
- [🏔 Aerial, Drone and Geospatial](#aerial-drone-and-geospatial)
- [🤖 Robotics, Navigation and Simulation](#robotics-navigation-and-simulation)
- [🗺 SLAM, Mapping and Localization](#slam-mapping-and-localization)
- [🌀 Dynamic and 4D Scenes](#dynamic-and-4d-scenes)
- [🗜 Compression and File Formats](#compression-and-file-formats)
- [✨ Quality, Anti-Aliasing and Robustness](#quality-anti-aliasing-and-robustness)
- [💡 Reflections, Relighting and Appearance](#reflections-relighting-and-appearance)
- [🕸 Mesh and Surface Extraction](#mesh-and-surface-extraction)
- [🪄 Generative 3DGS](#generative-3dgs)
- [✂️ Editing, Segmentation and Semantics](#editing-segmentation-and-semantics)
- [🧑 Humans, Avatars and Medical](#humans-avatars-and-medical)
- [🌐 Web Viewers and Renderers](#web-viewers-and-renderers)
- [🖥 Desktop, Mobile and VR Viewers](#desktop-mobile-and-vr-viewers)
- [🎮 Game Engines and 3D Software](#game-engines-and-3d-software)
- [🛠 Capture Pipelines, Converters and Tools](#capture-pipelines-converters-and-tools)
- [🤗 Hugging Face](#hugging-face)
- [📊 Datasets and Benchmarks](#datasets-and-benchmarks)
- [📚 Surveys, Awesome Lists and Tutorials](#surveys-awesome-lists-and-tutorials)
- [📱 Apps and Hosted Services](#apps-and-hosted-services)
- [🧭 Related Alpen Lists](#related-alpen-lists)
- [🤝 Contributing](#contributing)
- [📜 License](#license)

---

## Foundational Papers and Reference Implementations

The original 3D Gaussian Splatting work from Inria and the reference code everything else builds on.

- **[3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)** - Project page of the original SIGGRAPH 2023 paper by Kerbl, Kopanas, Leimkühler and Drettakis, with video, datasets and pretrained models.
- **[3DGS paper on arXiv](https://arxiv.org/abs/2308.04079)** - The preprint of "3D Gaussian Splatting for Real-Time Radiance Field Rendering".
- **[gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)** - Original reference implementation of 3D Gaussian Splatting (training, rendering and SIBR viewers); research and evaluation use only under its own license.
- **[diff-gaussian-rasterization](https://github.com/graphdeco-inria/diff-gaussian-rasterization)** - The differentiable CUDA rasterizer used by the original implementation and by many follow-up projects.
- **[hierarchical-3d-gaussians](https://github.com/graphdeco-inria/hierarchical-3d-gaussians)** - Hierarchical 3D Gaussians for real-time rendering of very large datasets (SIGGRAPH 2024).
- **[gaussian-splatting-relighting](https://github.com/graphdeco-inria/gaussian-splatting-relighting)** - Official implementation of "A Diffusion Approach to Radiance Field Relighting using Multi-Illumination Synthesis".

## Training Frameworks and Libraries

Open source trainers, rasterizers and research frameworks for optimizing Gaussian splats from images or video.

- **[gsplat](https://github.com/nerfstudio-project/gsplat)** - CUDA-accelerated differentiable rasterization library for Gaussian splatting with a clean Python API and many training strategies.
- **[nerfstudio](https://github.com/nerfstudio-project/nerfstudio)** - Modular framework for NeRFs and Gaussian splats; its Splatfacto method is built on gsplat.
- **[Brush](https://github.com/ArthurBrussee/brush)** - Cross-platform 3D reconstruction engine in Rust that trains and views splats on WebGPU, from desktop to browser and mobile.
- **[LichtFeld-Studio](https://github.com/MrNeRF/LichtFeld-Studio)** - Native C++/CUDA application to train, inspect, edit, automate and export 3D Gaussian Splatting scenes.
- **[OpenSplat](https://github.com/WebODM/OpenSplat)** - Production-grade 3DGS trainer with CPU and GPU support (CUDA, ROCm, Metal) for Windows, Mac and Linux.
- **[3DGRUT](https://github.com/nv-tlabs/3dgrut)** - NVIDIA's ray tracing and hybrid rasterization of Gaussian particles, supporting fisheye and other distorted cameras.
- **[GauStudio](https://github.com/GAP-LAB-CUHK-SZ/gaustudio)** - Modular framework for 3D Gaussian Splatting and beyond, with support for several algorithms and mesh export.
- **[gaussian-splatting-lightning](https://github.com/yzslab/gaussian-splatting-lightning)** - PyTorch Lightning framework bundling many derived 3DGS algorithms with an interactive web viewer.
- **[Gaussian-Splatting-Toolkit](https://github.com/Gaussian-Splatting-Toolkit/Gaussian-Splatting-Toolkit)** - Collection of tools that streamline preparing data and training Gaussian splats.
- **[Grendel-GS](https://github.com/nyu-systems/Grendel-GS)** - Distributed training of 3DGS across many GPUs for very large scenes and high-resolution images (ICLR 2025).
- **[CLM-GS](https://github.com/nyu-systems/CLM-GS)** - Offloads Gaussians to CPU memory to train large scenes on a single consumer GPU (ASPLOS 2026).
- **[Taming 3DGS](https://github.com/humansensinglab/taming-3dgs)** - High-quality radiance fields with a limited training budget, using a fast, budget-aware densification.
- **[3DGS-MCMC](https://github.com/ubc-vision/3dgs-mcmc)** - 3D Gaussian Splatting as Markov Chain Monte Carlo, removing heuristic densification rules.
- **[Speedy-Splat](https://github.com/j-alex-hanson/speedy-splat)** - Pruning-based speedups for both training and rendering of 3DGS (CVPR 2025).
- **[FastGS](https://github.com/fastgs/FastGS)** - Trains 3D Gaussian Splatting in minutes using multi-view-consistent densification and pruning.
- **[LiteGS](https://github.com/MooreThreads/LiteGS)** - Refactored 3DGS codebase that trains scenes in under a minute.
- **[FasterGS](https://github.com/GoogolplexGoodenough/FasterGS)** - Workload-balanced Gaussian splatting for faster training and rendering.
- **[faster-gaussian-splatting](https://github.com/nerficg-project/faster-gaussian-splatting)** - Efficient and research-friendly Gaussian splatting framework built on NeRFICG.
- **[fast-gaussian-rasterization](https://github.com/dendenxu/fast-gaussian-rasterization)** - Geometry-shader-based, globally sorted CUDA rasterizer that is several times faster than the original.
- **[3DGS-LM](https://github.com/lukasHoel/3DGS-LM)** - Accelerates 3DGS optimization by replacing Adam with a Levenberg-Marquardt solver.
- **[VkSplat](https://github.com/harry7557558/vksplat)** - High-performance 3DGS training implemented in Vulkan compute.
- **[Spirula Studio](https://github.com/harry7557558/spirula-studio)** - Cross-vendor 3DGS trainer that goes from video to splat to mesh on Vulkan or CUDA.
- **[perf-gs](https://github.com/electronicarts/perf-gs)** - Fast, lean, cross-vendor, Slang-based 3D Gaussian splatting training and rendering from EA.
- **[msplat](https://github.com/rayanht/msplat)** - Metal-accelerated 3D Gaussian Splatting for Apple Silicon.
- **[FriendlySplat](https://github.com/AshadowZ/FriendlySplat)** - User-friendly open source Gaussian splatting training toolkit.
- **[slang-splat](https://github.com/MichaelMoroz/slang-splat)** - Gaussian splatting implemented with SlangPy.
- **[torch-splatting](https://github.com/hbb1/torch-splatting)** - Pure PyTorch implementation of 3D Gaussian splatting, handy for learning and prototyping.
- **[taichi_3d_gaussian_splatting](https://github.com/wanmeihuali/taichi_3d_gaussian_splatting)** - Unofficial Taichi implementation of 3D Gaussian splatting.
- **[gaussian_splatting (PyTorch)](https://github.com/joeyan/gaussian_splatting)** - Unofficial implementation of 3D Gaussian splatting in PyTorch and CUDA.
- **[3dgs-warp-scratch](https://github.com/guoriyue/3dgs-warp-scratch)** - Build 3D Gaussian Splatting from scratch with NVIDIA Warp.
- **[NeRFBaselines](https://github.com/nerfbaselines/nerfbaselines)** - Unified benchmarking and running of NeRF and Gaussian splatting methods with reproducible environments.

## Structure from Motion and Camera Poses

Camera pose estimation and sparse reconstruction, the usual first step before training splats.

- **[COLMAP](https://github.com/colmap/colmap)** - General-purpose structure-from-motion and multi-view stereo pipeline; the default pose source for most 3DGS tools.
- **[GLOMAP](https://github.com/colmap/glomap)** - Global structure-from-motion that is much faster than incremental COLMAP with comparable accuracy.
- **[pycolmap](https://github.com/colmap/pycolmap)** - Python bindings for COLMAP, convenient for scripted reconstruction pipelines.
- **[hloc](https://github.com/cvg/Hierarchical-Localization)** - Hierarchical localization toolbox for SfM and visual localization with learned features and matchers.
- **[LightGlue](https://github.com/cvg/LightGlue)** - Fast and accurate local feature matcher, widely used to build better SfM models.
- **[glue-factory](https://github.com/cvg/glue-factory)** - Training library for local feature detectors and matchers such as LightGlue.
- **[pixel-perfect-sfm](https://github.com/cvg/pixel-perfect-sfm)** - Refines keypoints and SfM models for sub-pixel accurate reconstructions.
- **[VGGSfM](https://github.com/facebookresearch/vggsfm)** - Visual geometry grounded deep structure from motion, a fully differentiable SfM pipeline.
- **[OpenSfM](https://github.com/mapillary/OpenSfM)** - Open source structure-from-motion library from Mapillary, used inside OpenDroneMap.
- **[OpenMVG](https://github.com/openMVG/openMVG)** - Open multiple view geometry library with SfM pipelines.
- **[AliceVision](https://github.com/alicevision/AliceVision)** - Photogrammetric computer vision framework behind Meshroom.
- **[Meshroom](https://github.com/alicevision/Meshroom)** - Free open source 3D reconstruction software based on AliceVision.
- **[OpenMVS](https://github.com/cdcseacave/openMVS)** - Multi-view stereo, mesh reconstruction and texturing library that complements SfM output.
- **[Radiance-Fields-from-VGGSfM-Mast3r](https://github.com/hwanhuh/Radiance-Fields-from-VGGSfM-Mast3r)** - Gaussian splatting initialized from VGGSfM and MASt3R poses, with a comparison against COLMAP.
- **[nerfstudio data tools](https://docs.nerf.studio/quickstart/custom_dataset.html)** - Documentation for processing your own images, videos and 360 captures into poses for training.

## Pose-Free and Feed-Forward Reconstruction

Methods that predict poses, depth or Gaussians directly from a few images in a single forward pass, without per-scene optimization.

- **[VGGT](https://github.com/facebookresearch/vggt)** - Visual Geometry Grounded Transformer that predicts cameras, depth and point maps from many views in seconds.
- **[DUSt3R](https://github.com/naver/dust3r)** - Geometric 3D vision made easy: dense pointmaps from uncalibrated, unposed image pairs.
- **[MASt3R](https://github.com/naver/mast3r)** - Grounding image matching in 3D, adding dense local features and metric pointmaps on top of DUSt3R.
- **[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)** - Predicts spatially consistent geometry and camera poses from arbitrary views, with a Gaussian splat head.
- **[Pi3](https://github.com/yyfz/Pi3)** - Permutation-equivariant visual geometry learning for pose-free feed-forward reconstruction.
- **[MapAnything](https://github.com/facebookresearch/map-anything)** - Universal feed-forward metric 3D reconstruction that accepts optional inputs such as intrinsics and poses.
- **[Fast3R](https://github.com/facebookresearch/fast3r)** - Scales DUSt3R-style reconstruction to over a thousand images in a single forward pass.
- **[SHARP](https://github.com/apple-aiml-research/ml-sharp)** - Apple's monocular view synthesis that turns a single photo into a 3D Gaussian representation in under a second.
- **[InstantSplat](https://github.com/NVlabs/InstantSplat)** - Sparse-view, SfM-free Gaussian splatting in seconds using DUSt3R geometry.
- **[InstantSplat++](https://github.com/phai-lab/InstantSplatPP)** - Improved InstantSplat framework for sparse-view reconstruction.
- **[AnySplat](https://github.com/Sage-PhysicalAI/AnySplat)** - Feed-forward 3D Gaussian splatting from unconstrained, unposed views (SIGGRAPH Asia 2025).
- **[NoPoSplat](https://github.com/cvg/NoPoSplat)** - Simple 3D Gaussian splats from sparse unposed images, no poses needed (ICLR 2025 Oral).
- **[YoNoSplat](https://github.com/cvg/YoNoSplat)** - One model for feed-forward 3DGS from both posed and unposed, sparse or dense inputs.
- **[pixelSplat](https://github.com/dcharatan/pixelsplat)** - 3D Gaussian splats from image pairs for scalable generalizable reconstruction.
- **[MVSplat](https://github.com/donydchen/mvsplat)** - Efficient feed-forward 3DGS from sparse multi-view images using cost volumes.
- **[MVSplat360](https://github.com/donydchen/mvsplat360)** - Feed-forward 360-degree scene synthesis from sparse views with a video diffusion prior.
- **[DepthSplat](https://github.com/cvg/depthsplat)** - Connects Gaussian splatting and depth for feed-forward reconstruction.
- **[ReSplat](https://github.com/cvg/resplat)** - Learns recurrent Gaussian splats that are refined over several feed-forward iterations.
- **[ZipSplat](https://github.com/cvg/ZipSplat)** - Feed-forward splats with fewer Gaussians and better quality.
- **[VolSplat](https://github.com/ziplab/VolSplat)** - Voxel-aligned feed-forward Gaussian splatting that replaces pixel-aligned prediction.
- **[ZPressor](https://github.com/ziplab/ZPressor)** - Bottleneck-aware compression for scalable feed-forward 3DGS (NeurIPS 2025).
- **[MVSGaussian](https://github.com/TQTQliu/MVSGaussian)** - Fast generalizable Gaussian splatting reconstruction from multi-view stereo.
- **[FreeSplat](https://github.com/wangys16/FreeSplat)** - Generalizable 3DGS for free-view synthesis of indoor scenes.
- **[Splatt3R](https://github.com/btsmart/splatt3r)** - Zero-shot Gaussian splatting from uncalibrated image pairs built on MASt3R.
- **[FreeSplatter](https://github.com/TencentARC/FreeSplatter)** - Pose-free Gaussian splatting for sparse-view 3D reconstruction (ICCV 2025).
- **[PF3plat](https://github.com/cvlab-kaist/PF3plat)** - Pose-free feed-forward 3D Gaussian splatting (ICML 2025).
- **[SelfSplat](https://github.com/Gynjn/selfsplat)** - Pose-free and 3D-prior-free generalizable 3D Gaussian splatting.
- **[SPFSplat](https://github.com/ranrhuang/SPFSplat)** - Self-supervised pose-free 3DGS from sparse views (ICCV 2025 Highlight).
- **[NAS3R](https://github.com/ranrhuang/NAS3R)** - Self-supervised 3D reconstruction from none to all views.
- **[Splatter Image](https://github.com/szymanowiczs/splatter-image)** - Ultra-fast single-view 3D reconstruction that predicts one Gaussian per pixel (CVPR 2024).
- **[Splatter-360](https://github.com/thucz/splatter360)** - Generalizable 360-degree Gaussian splatting from wide-baseline panoramas.
- **[PanSplat](https://github.com/chengzhag/PanSplat)** - 4K panorama synthesis with feed-forward Gaussian splatting.
- **[LongSplat](https://github.com/NVlabs/LongSplat)** - Robust unposed 3D Gaussian splatting for casual long videos (ICCV 2025).
- **[VGGT-X](https://github.com/Linketic/VGGT-X)** - Applies VGGT to dense novel view synthesis with many input views.
- **[Uni3R](https://github.com/HorizonRobotics/Uni3R)** - Unified 3D reconstruction and semantic understanding from unposed multi-view images.
- **[EmbodiedSplat](https://github.com/0nandon/EmbodiedSplat)** - Online feed-forward semantic 3DGS for open-vocabulary scene understanding.
- **[Feat2GS](https://github.com/fanegg/Feat2GS)** - Probes the 3D awareness of visual foundation models through Gaussian splatting.
- **[Wild Gaussian Splatting](https://github.com/nerlfield/wild-gaussian-splatting)** - Quick DUSt3R plus Gaussian splatting pipeline.
- **[MegaSynth](https://github.com/hwjiang1510/MegaSynth)** - Scales up 3D scene reconstruction with synthesized data.
- **[LGTM](https://github.com/apple-aiml-research/ml-lgtm)** - Less Gaussians, texture more: 4K feed-forward textured splatting.
- **[EDGS](https://github.com/CompVis/EDGS)** - Eliminates densification, initializing Gaussians from dense correspondences for faster convergence.

## Large-Scale, Urban and Outdoor Scenes

City-scale, street-level and unbounded outdoor reconstruction, including autonomous driving scenes.

- **[CityGaussian](https://github.com/Linketic/CityGaussian)** - CityGaussian series for high-quality large-scale scene reconstruction with Gaussians (ECCV 2024 and ICLR 2025).
- **[CityGS-X](https://github.com/gyy456/CityGS-X)** - Scalable architecture for efficient and geometrically accurate large-scale reconstruction.
- **[VastGaussian (unofficial)](https://github.com/kangpeilun/VastGaussian)** - Community re-implementation of VastGaussian for large scene reconstruction.
- **[Momentum-GS](https://github.com/Jixuan-Fan/Momentum-GS)** - Momentum Gaussian self-distillation for high-quality large scene reconstruction.
- **[DOGS](https://github.com/AIBluefisher/DOGS)** - Distributed-oriented Gaussian splatting for large-scale 3D reconstruction via ADMM.
- **[LoG](https://github.com/zju3dv/LoG)** - Level of Gaussians for city-scale scenes with a level-of-detail structure.
- **[Octree-GS](https://github.com/city-super/Octree-GS)** - Level-of-detail structured 3D Gaussians for consistent real-time rendering.
- **[Scaffold-GS](https://github.com/city-super/Scaffold-GS)** - Structured 3D Gaussians anchored to a sparse grid for view-adaptive rendering.
- **[V3DG](https://github.com/city-super/V3DG)** - Virtualized 3D Gaussians with flexible cluster-based level of detail (SIGGRAPH 2025).
- **[Proxy-GS](https://github.com/Visionary-Laboratory/Proxy-GS)** - Unified occlusion priors for training and inference of structured large-scale 3DGS.
- **[Horizon-GS](https://github.com/Sage-PhysicalAI/HorizonGS)** - Unified 3D Gaussian splatting that merges aerial and street views for large scenes (CVPR 2025).
- **[PINGS](https://github.com/PRBonn/PINGS)** - Gaussian splatting meets distance fields within a point-based implicit map.
- **[Street Gaussians](https://github.com/zju3dv/street_gaussians)** - Modeling dynamic urban scenes with Gaussian splatting (ECCV 2024).
- **[street-gaussians-ns](https://github.com/LightwheelAI/street-gaussians-ns)** - Unofficial Street Gaussians implementation for nerfstudio.
- **[S3Gaussian](https://github.com/nnanhuang/S3Gaussian)** - Self-supervised street Gaussians for autonomous driving.
- **[DrivingGaussian](https://github.com/VDIGPKU/DrivingGaussian)** - Composite Gaussian splatting for surrounding dynamic driving scenes.
- **[HUGS](https://github.com/hyzhou404/HUGS)** - Holistic urban 3D scene understanding via Gaussian splatting.
- **[StreetUnveiler](https://github.com/DavidXu-JJ/StreetUnveiler)** - Removes objects from street scenes with semantic-aware 2D Gaussian splatting.
- **[SplatAD](https://github.com/carlinds/splatad)** - Real-time lidar and camera rendering with 3DGS for autonomous driving.
- **[MTGS](https://github.com/OpenDriveLab/MTGS)** - Multi-traversal Gaussian splatting for driving scenes.
- **[bilateral-driving](https://github.com/BigCiLeng/bilateral-driving)** - Unifies appearance codes and bilateral grids for driving scene Gaussian splatting.
- **[GaussianRPG](https://github.com/GimpelZhang/GaussianRPG)** - Open source Gaussian rendering playground for an autonomous driving closed-loop simulator.
- **[DashSplat](https://github.com/R44VC0RP/dashsplat)** - Turns dashcam footage into a drivable Gaussian splat world.
- **[GaussianCity](https://github.com/hzxie/GaussianCity)** - Generative Gaussian splatting for unbounded 3D city generation.
- **[SCube](https://github.com/nv-tlabs/SCube)** - Instant large-scale scene reconstruction using voxel splats (NeurIPS 2024).
- **[WildGaussians](https://github.com/jkulhanek/wild-gaussians)** - 3D Gaussian splatting in the wild, handling appearance changes and transient objects.
- **[Gaussian in the Wild](https://github.com/EastbeanZhang/Gaussian-Wild)** - 3D Gaussian splatting for unconstrained photo collections.

## Aerial, Drone and Geospatial

The Alpen Robotics corner: drone and aerial capture, georeferencing, terrain, and delivering splats on maps and in 3D Tiles.

- **[DroneSplat](https://github.com/BITyia/DroneSplat)** - 3DGS for robust reconstruction from in-the-wild drone imagery with dynamic distractors (CVPR 2025).
- **[Skyfall-GS](https://github.com/jayin92/Skyfall-GS)** - Synthesizes immersive 3D urban scenes from satellite imagery.
- **[Urban-GS](https://github.com/wangm-buaa/Urban-GS)** - Unified 3DGS framework for aerial urban reconstruction (CVPR 2026 Highlight).
- **[HiDeGS](https://github.com/SongJiang-WHU/HiDeGS)** - High-frequency detail-enhanced Gaussian splatting for UAV multi-view reconstruction.
- **[Ortho-3DGS](https://github.com/alexzhenglong/Ortho-3DGS)** - True digital orthophoto generation from UAV imagery using Gaussian splatting.
- **[ARSGaussian](https://github.com/WenjuanZhang-aircas/ARSGaussian)** - Gaussian splatting with LiDAR for aerial remote sensing novel view synthesis.
- **[SkySplat](https://github.com/NanCheng2001/SkySplat-main)** - Generalizable Gaussian splatting from multi-temporal satellite images (AAAI 2026).
- **[SA-GS](https://github.com/CosyXu/SA-GS)** - Season-aware affine 3D Gaussian splatting for satellite imagery.
- **[AerialMegaDepth](https://github.com/kvuong2711/aerial-megadepth)** - Learning aerial-ground reconstruction and view synthesis, with a fine-tuned MASt3R checkpoint (CVPR 2025).
- **[ForestSplats](https://github.com/WongiPark0628/ForestSplats)** - Deformable transient fields for Gaussian splatting in forest environments (WACV 2026).
- **[georeferenced_gsplat](https://github.com/manudelu/georeferenced_gsplat)** - Gaussian splatting pipeline from GPS-tagged drone images to georeferenced, correctly scaled models.
- **[Project_Aspromonte](https://github.com/diego-barreca-2004/Project_Aspromonte)** - Georeferenced 3DGS and change detection from GoPro mountain-trail video, refined against an open LiDAR terrain model.
- **[GeoRefGS](https://www.mdpi.com/2504-446X/10/3/195)** - Paper on georeferenced 3DGS from UAV platforms that makes the geographic transform part of training (no code link).
- **[OpenReco](https://github.com/abhibagul/OpenReco)** - Open source drone photogrammetry with SfM, georeferencing, DSM/DTM, orthomosaics and an experimental gsplat branch.
- **[OpenDroneMap (ODM)](https://github.com/OpenDroneMap/ODM)** - Open source toolkit for processing aerial imagery into maps, point clouds, meshes and orthophotos.
- **[WebODM](https://github.com/WebODM/WebODM)** - User-friendly web interface for ODM and drone mapping projects.
- **[GSplat-3DTiles](https://github.com/yangjs6/splat-3dtiles)** - Converts 3D Gaussian splats into Cesium 3D Tiles.
- **[3D Tiles](https://github.com/CesiumGS/3d-tiles)** - Open specification for streaming massive heterogeneous 3D geospatial datasets.
- **[CesiumJS](https://github.com/CesiumGS/cesium)** - Open source JavaScript library for 3D globes and maps with 3D Tiles streaming.
- **[Cesium for Unreal](https://github.com/CesiumGS/cesium-unreal)** - Streams 3D Tiles and global terrain into Unreal Engine.
- **[3DTilesRendererJS](https://github.com/NASA-AMMOS/3DTilesRendererJS)** - Three.js renderer for 3D Tiles, with community plugins for splat tiles.
- **[3D-Tiles-RendererJS-3DGS-Plugin](https://github.com/WilliamLiu-1997/3D-Tiles-RendererJS-3DGS-Plugin)** - Gaussian splat tile plugin that streams splats through 3d-tiles-renderer.
- **[3DTiles-Inspector](https://github.com/WilliamLiu-1997/3DTiles-Inspector)** - Interactive 3D Tiles editor for geospatial alignment and inspection.
- **[maplibre-gl-splat](https://github.com/opengeos/maplibre-gl-splat)** - MapLibre GL JS plugin for visualizing Gaussian splats on a web map.
- **[mapbox-3d-tiles](https://github.com/yangjs6/mapbox-3d-tiles)** - Integrates three.js with Mapbox GL to render 3D Tiles, 3DGS and glTF.
- **[maplibre-three-plugin](https://github.com/dvt3d/maplibre-three-plugin)** - Bridge between MapLibre GL JS and three.js for 3D content on maps.
- **[gotiler](https://github.com/mfbonfigli/gotiler)** - Fast out-of-core converter from point clouds and Gaussian splats to 3D Tiles.
- **[KHR_gaussian_splatting](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_gaussian_splatting/README.md)** - Ratified Khronos glTF extension for storing 3D Gaussian splats in standard assets.
- **[Open3Dmap](https://github.com/x4dqn/Open3Dmap)** - Open source platform for GPS-anchored 3D mapping from crowd-sourced captures.
- **[PDAL](https://github.com/PDAL/PDAL)** - Point Data Abstraction Library for translating and processing point cloud data.
- **[Potree](https://github.com/potree/potree)** - WebGL point cloud viewer for large LiDAR datasets.
- **[PotreeConverter](https://github.com/potree/PotreeConverter)** - Builds Potree octrees from LAS, LAZ and PLY point clouds.
- **[UAVScenes](https://github.com/sijieaaa/UAVScenes)** - Multi-modal UAV dataset with images and LiDAR for scene understanding and reconstruction.
- **[Oxford Spires Dataset](https://github.com/ori-drs/oxford_spires_dataset)** - Lidar-visual dataset with ground-truth 3D map for SLAM, NeRF and splatting benchmarks (IJRR 2025).
- **[MatrixCity](https://github.com/city-super/MatrixCity)** - Large-scale city dataset with aerial and street views for city-scale neural rendering.

## Robotics, Navigation and Simulation

Using Gaussian splats as maps, simulators and training data for robots, drones and manipulators.

- **[ROSplat](https://github.com/shadygm/ROSplat)** - Online ROS 2-based Gaussian splatting visualizer.
- **[Splat-Nav](https://github.com/chengine/splatnav)** - Safe real-time robot navigation planned directly in Gaussian splatting maps.
- **[SousVide](https://github.com/StanfordMSL/SousVide)** - Trains drone visuomotor policies inside a Gaussian splat environment.
- **[Vid2Sim](https://github.com/vid2sim/Vid2Sim)** - Turns monocular videos into interactive simulation environments for training embodied agents.
- **[nbv_gym](https://github.com/chengine/nbv_gym)** - Nerfstudio plugin for benchmarking next-best-view selection methods.
- **[GaussNav](https://github.com/XiaohanLei/GaussNav)** - Gaussian splatting for visual navigation.
- **[ActiveSplat](https://github.com/Li-Yuetao/ActiveSplat)** - High-fidelity scene reconstruction through active Gaussian splatting (RA-L 2025).
- **[ActiveGS](https://github.com/dmar-bonn/active-gs)** - Active scene reconstruction using Gaussian splatting (RA-L 2025).
- **[GauSS-MI](https://github.com/JohannaXie/GauSS-MI)** - Gaussian splatting Shannon mutual information for active 3D reconstruction (RSS 2025).
- **[FisherRF](https://github.com/JiangWenPL/FisherRF)** - Active view selection and uncertainty quantification for radiance fields.
- **[Habitat-GS](https://github.com/zju3dv/habitat-gs)** - High-fidelity navigation simulator with dynamic Gaussian splatting avatars.
- **[EmbodiedSplat](https://github.com/gchhablani/embodied-splat-v1)** - Personalized real-to-sim-to-real navigation with Gaussian splats.
- **[ReaDy-Go](https://github.com/syeon-yoo/ready-go)** - Real-to-sim dynamic Gaussian splatting simulation for navigation.
- **[SplatSearch](https://github.com/Quest2GM/SplatSearch)** - Instance image-goal navigation using Gaussian splatting and diffusion models.
- **[LagMemo](https://github.com/weekgoodday/LagMemo)** - Language 3D Gaussian splatting memory for multi-modal open-vocabulary navigation.
- **[ManiGaussian](https://github.com/GuanxingLu/ManiGaussian)** - Dynamic Gaussian splatting for multi-task robotic manipulation (ECCV 2024).
- **[GaussianGrasper](https://github.com/MrSecant/GaussianGrasper)** - 3D language Gaussian splatting for open-vocabulary robotic grasping.
- **[RoboSplat](https://github.com/Sage-PhysicalAI/RoboSplat)** - Novel demonstration generation with Gaussian splatting for robot learning (RSS 2025).
- **[SplatSim](https://github.com/qureshinomaan/SplatSim)** - Zero-shot sim-to-real transfer of RGB manipulation policies using Gaussian splatting.
- **[real2sim-eval](https://github.com/kywind/real2sim-eval)** - Real-to-sim robot policy evaluation with Gaussian splat simulation.
- **[RoboSimGS](https://github.com/Maxwell-Zhao/RoboSimGS)** - High-fidelity simulated data generation for real-world zero-shot robotic manipulation.
- **[Spring-Gaus](https://github.com/Colmar-zlicheng/Spring-Gaus)** - Reconstruction and simulation of elastic objects with spring-mass 3D Gaussians.
- **[PhysSplat](https://github.com/Maxwell-Zhao/PhysSplat)** - Efficient physics simulation for 3D scenes via MLLM-guided Gaussian splatting.
- **[6DGS](https://github.com/mbortolon97/6dgs)** - 6D pose estimation from a single image using Gaussian splatting.
- **[GS-SDF](https://github.com/hku-mars/GS-SDF)** - LiDAR-augmented Gaussian splatting and neural SDF for geometrically consistent rendering and reconstruction.
- **[LiDAR-GS](https://github.com/cqf7419/LiDAR-GS)** - Real-time LiDAR re-simulation using Gaussian splatting.
- **[GS-LiDAR](https://github.com/LogosIntelligenceLab/GS-LiDAR)** - Generates realistic LiDAR point clouds with panoramic Gaussian splatting.
- **[3DGS for Isaac Sim model city](https://github.com/rakeshsuthar6322/3d_gaussian_splatting_for_model_city)** - 3DGS pipeline for building Isaac Sim USD environments.
- **[omni-3dgs-extension](https://github.com/j3soon/omni-3dgs-extension)** - Unofficial 3DGS extension for NVIDIA Omniverse.
- **[Awesome 3D Gaussian Splatting in Robotics](https://github.com/zstsandy/Awesome-3D-Gaussian-Splatting-in-Robotics)** - Curated list of papers on Gaussian splatting for robotics.
- **[Awesome-Robotics-3D](https://github.com/zubair-irshad/Awesome-Robotics-3D)** - Curated 3D vision papers for robotics in the era of large models.
- **[ROS 2](https://github.com/ros2/ros2)** - The Robot Operating System 2 meta repository, the usual glue between sensors, SLAM and planners.
- **[Nav2](https://github.com/ros-navigation/navigation2)** - ROS 2 navigation stack for mobile robots.
- **[Isaac Sim](https://github.com/isaac-sim/IsaacSim)** - NVIDIA robotics simulation platform; splat scenes can be brought in through Omniverse.
- **[Isaac Lab](https://github.com/isaac-sim/IsaacLab)** - GPU-accelerated robot learning framework on Isaac Sim.
- **[unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2)** - Official C++ SDK for Unitree robots, including quadrupeds.
- **[unitree_ros2](https://github.com/unitreerobotics/unitree_ros2)** - ROS 2 packages and message definitions for Unitree robots.
- **[unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym)** - Reinforcement learning environments and training code for Unitree legged robots.
- **[unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco)** - MuJoCo simulation for Unitree robots using the same SDK interface as hardware.

## SLAM, Mapping and Localization

Simultaneous localization and mapping with Gaussians as the map, plus visual localization against splat scenes.

- **[SplaTAM](https://github.com/spla-tam/SplaTAM)** - Splat, track and map 3D Gaussians for dense RGB-D SLAM (CVPR 2024).
- **[MonoGS](https://github.com/muskie82/MonoGS)** - Gaussian splatting SLAM for monocular, stereo and RGB-D cameras (CVPR 2024 Highlight).
- **[Gaussian-SLAM](https://github.com/VladimirYugay/Gaussian-SLAM)** - Photo-realistic dense SLAM with Gaussian splatting.
- **[LoopSplat](https://github.com/GradientSpaces/LoopSplat)** - Loop closure by registering 3D Gaussian submaps (3DV 2025).
- **[MAGiC-SLAM](https://github.com/VladimirYugay/MAGiC-SLAM)** - Multi-agent Gaussian globally consistent SLAM (CVPR 2025).
- **[Splat-SLAM](https://github.com/google-research/Splat-SLAM)** - Globally optimized RGB-only SLAM with 3D Gaussians.
- **[DROID-Splat](https://github.com/ChenHoy/DROID-Splat)** - End-to-end SLAM with calibration, monocular priors and dense rendering.
- **[WildGS-SLAM](https://github.com/GradientSpaces/WildGS-SLAM)** - Monocular Gaussian splatting SLAM in dynamic environments (CVPR 2025).
- **[RTG-SLAM](https://github.com/MisEty/RTG-SLAM)** - Real-time 3D reconstruction at scale using Gaussian splatting.
- **[OpenGS-SLAM](https://github.com/3DAgentWorld/OpenGS-SLAM)** - RGB-only Gaussian splatting SLAM for unbounded outdoor scenes.
- **[RGBD-3DGS-SLAM](https://github.com/jagennath-hari/RGBD-3DGS-SLAM)** - Gaussian splatting SLAM that uses a monocular network to estimate depth.
- **[SEGS-SLAM](https://github.com/leaner-forever/SEGS-SLAM)** - Structure-enhanced 3D Gaussian splatting SLAM with appearance embedding.
- **[MM3DGS-SLAM](https://github.com/VITA-Group/MM3DGS-SLAM)** - Multi-modal 3DGS SLAM using vision, depth and inertial measurements (IROS 2024).
- **[VINGS-Mono](https://github.com/Fudan-MAGIC-Lab/VINGS-Mono)** - Visual-inertial Gaussian splatting monocular SLAM in large scenes.
- **[VIGS-SLAM](https://github.com/cvg/VIGS-SLAM)** - Visual-inertial Gaussian splatting SLAM.
- **[Gaussian-LIC](https://github.com/APRIL-ZJU/Gaussian-LIC)** - LiDAR-inertial-camera Gaussian splatting SLAM in real time.
- **[GS-LIVM](https://github.com/xieyuser/GS-LIVM)** - Real-time photo-realistic LiDAR-inertial-visual mapping with Gaussian splatting (ICCV 2025).
- **[LiDAR-GS-SLAM](https://github.com/Lab-of-AI-and-Robotics/LiDAR-GS-SLAM)** - Real-time LiDAR Gaussian splatting SLAM with geometry-aware covariance.
- **[GSFusion](https://github.com/ethz-mrl/GSFusion)** - Online RGB-D mapping where Gaussian splatting meets TSDF fusion.
- **[Splat-LOAM](https://github.com/rvp-group/Splat-LOAM)** - 2D Gaussian splatting based LiDAR odometry and mapping (ICCV 2025).
- **[2DGS-SLAM](https://github.com/PRBonn/2DGS-SLAM)** - Globally consistent RGB-D SLAM with 2D Gaussian splatting.
- **[EGG-Fusion](https://github.com/panxkun/eggfusion)** - Efficient 3D reconstruction with Gaussian splatting fusion (SIGGRAPH Asia 2025).
- **[SGS-SLAM](https://github.com/ShuhongLL/SGS-SLAM)** - Semantic Gaussian splatting for neural dense SLAM (ECCV 2024).
- **[Hier-SLAM](https://github.com/LeeBY68/Hier-SLAM)** - Semantic Gaussian splatting SLAM with hierarchical categorical representation.
- **[OpenGS-SLAM (open-set)](https://github.com/YOUNG-bit/open_semantic_slam)** - Open-set dense semantic SLAM with 3D Gaussian splatting (ICRA 2025).
- **[GS3LAM](https://github.com/lif314/GS3LAM)** - Gaussian semantic splatting SLAM (ACM MM 2024).
- **[LEGO-SLAM](https://github.com/Lab-of-AI-and-Robotics/LEGO-SLAM)** - Language-embedded Gaussian optimization SLAM.
- **[DG-SLAM](https://github.com/LogosIntelligenceLab/DG-SLAM)** - Robust dynamic Gaussian splatting SLAM with hybrid pose optimization.
- **[MAC-Ego3D](https://github.com/Xiaohao-Xu/MAC-Ego3D)** - Multi-agent Gaussian consensus for real-time collaborative ego-motion and photorealistic 3D reconstruction.
- **[4DTAM](https://github.com/muskie82/4dtam)** - Non-rigid tracking and mapping via dynamic surface Gaussians.
- **[MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM)** - Real-time dense SLAM with 3D reconstruction priors.
- **[GS-CPR](https://github.com/XRIM-Lab/GS-CPR)** - Efficient camera pose refinement via 3D Gaussian splatting (ICLR 2025).
- **[SplatLoc](https://github.com/zhaihongjia/SplatLoc)** - 3DGS-based visual localization for augmented reality.
- **[GSplatLoc](https://github.com/be2rlab/gsplatloc)** - Grounding keypoint descriptors into 3D Gaussian splatting for improved visual localization.
- **[LoGS](https://github.com/RPL-CS-UCL/gs_localization)** - Visual localization via Gaussian splatting with fewer training images (ICRA 2025).
- **[GsplatLoc](https://github.com/AtticusZeller/GsplatLoc)** - Ultra-precise pose optimization via 3DGS-based depth rendering.
- **[Awesome-NeRF-and-3DGS-SLAM](https://github.com/3D-Vision-World/awesome-NeRF-and-3DGS-SLAM)** - Comprehensive list of NeRF and 3DGS papers related to SLAM.
- **[Awesome-3DGS-SLAM](https://github.com/KwanWaiPang/Awesome-3DGS-SLAM)** - Paper survey for 3DGS SLAM.

## Dynamic and 4D Scenes

Gaussians that move: dynamic scene reconstruction, volumetric video and 4D generation.

- **[4D Gaussian Splatting (4DGaussians)](https://github.com/hustvl/4DGaussians)** - 4D Gaussian splatting for real-time dynamic scene rendering (CVPR 2024).
- **[4D Gaussian Splatting (real-time)](https://github.com/LogosIntelligenceLab/4d-gaussian-splatting)** - Real-time photorealistic dynamic scene representation and rendering with 4D Gaussian splatting (ICLR 2024).
- **[Dynamic 3D Gaussians](https://github.com/JonathonLuiten/Dynamic3DGaussians)** - Tracking by persistent dynamic view synthesis, the early dynamic Gaussians work.
- **[Deformable-3D-Gaussians](https://github.com/ingra14m/Deformable-3D-Gaussians)** - Deformable 3D Gaussians for high-fidelity monocular dynamic scene reconstruction.
- **[Spacetime Gaussians](https://github.com/oppo-us-research/SpacetimeGaussians)** - Spacetime Gaussian feature splatting for real-time dynamic view synthesis (CVPR 2024).
- **[SC-GS](https://github.com/CVMI-Lab/SC-GS)** - Sparse-controlled Gaussian splatting for editable dynamic scenes.
- **[Ex4DGS](https://github.com/juno181/Ex4DGS)** - Fully explicit dynamic Gaussian splatting (NeurIPS 2024).
- **[E-D3DGS](https://github.com/JeongminB/E-D3DGS)** - Per-Gaussian embedding-based deformation for deformable 3D Gaussian splatting.
- **[Swift4D](https://github.com/WuJH2001/Swift4d)** - Adaptive divide-and-conquer Gaussian splatting for compact and efficient dynamic scenes (ICLR 2025).
- **[MotionGS](https://github.com/RuijieZhu94/MotionGS)** - Explicit motion guidance for deformable 3D Gaussian splatting.
- **[GaussianFlow](https://github.com/Zerg-Overmind/GaussianFlow)** - Splatting Gaussian dynamics for 4D content creation.
- **[SplineGS](https://github.com/KAIST-VICLab/SplineGS)** - Motion-adaptive splines for real-time dynamic scenes from casual videos (CVPR 2025).
- **[MoDGS](https://github.com/Mobiuslqm/MoDGS)** - Dynamic Gaussian splatting from casually captured monocular videos with depth priors.
- **[4C4D](https://github.com/yangzf-1023/4C4D)** - 4 camera 4D Gaussian splatting.
- **[Instant4D](https://github.com/Zhanpeng1202/Instant4D)** - 4D Gaussian splatting in minutes (NeurIPS 2025).
- **[SplatFields](https://github.com/markomih/SplatFields)** - Neural Gaussian splats for sparse 3D and 4D reconstruction.
- **[QUEEN](https://github.com/NVlabs/queen)** - Quantized efficient encoding of dynamic Gaussians for streaming free-viewpoint videos.
- **[Dynamic-2DGS](https://github.com/hustvl/Dynamic-2DGS)** - Geometrically accurate radiance fields for dynamic objects.
- **[DG-Mesh](https://github.com/Isabella98Liu/DG-Mesh)** - Dynamic Gaussian mesh: consistent mesh reconstruction from monocular videos.
- **[GauSTAR](https://github.com/eth-ait/GauSTAR)** - Gaussian surface tracking and reconstruction (CVPR 2025).
- **[DAS3R](https://github.com/kai422/DAS3R)** - Dynamics-aware Gaussian splatting for static scene reconstruction from dynamic videos.
- **[DeGauss](https://github.com/BatFaceWayne/DeGauss)** - Dynamic-static decomposition with Gaussian splatting for distractor-free 3D reconstruction.
- **[VideoGS](https://github.com/AuthorityWang/VideoGS)** - V^3: viewing volumetric videos on mobiles via streamable 2D dynamic Gaussians.
- **[open4dgs-core](https://github.com/ASU-NEM-Labs/open4dgs-core)** - Tools for preparing multi-camera captures, initializing dynamic Gaussian scenes and exporting 4DGS.
- **[Open4D](https://github.com/open4dfoundation/Open4D)** - Code to process, compress, store and stream 4D Gaussian assets.
- **[DreamGaussian4D](https://github.com/jiawei-ren/dreamgaussian4d)** - Generative 4D Gaussian splatting.
- **[4DGen](https://github.com/VITA-Group/4DGen)** - Grounded 4D content generation with spatial-temporal consistency.
- **[4D LangSplat](https://github.com/zrporz/4DLangSplat)** - 4D language Gaussian splatting via multimodal large language models.
- **[awesome-4dgs](https://github.com/awesome-4dgs/awesome-4dgs)** - Curated list of papers, projects, code and datasets for 4D Gaussian splatting.

## Compression and File Formats

Making splats small and portable: formats, codecs and converters.

- **[SPZ](https://github.com/nianticlabs/spz)** - Niantic's file format for 3D Gaussian splats, roughly ten times smaller than PLY with little visible loss.
- **[splat-transform](https://github.com/playcanvas/splat-transform)** - CLI and library to convert, filter and compress splats between PLY, SPLAT, SPZ, SOG and more.
- **[SOG format](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/)** - PlayCanvas documentation for Spatially Ordered Gaussians, a compact format for web delivery.
- **[Self-Organizing Gaussians](https://github.com/fraunhoferhhi/Self-Organizing-Gaussians)** - Compresses splats by sorting their attributes into 2D grids (ECCV 2024).
- **[LightGaussian](https://github.com/VITA-Group/LightGaussian)** - Unbounded 3D Gaussian compression with 15x reduction and 200+ FPS (NeurIPS 2024 Spotlight).
- **[Compressed 3DGS (c3dgs)](https://github.com/KeKsBoTer/c3dgs)** - Compressed 3D Gaussian splatting for accelerated novel view synthesis.
- **[Compact-3DGS](https://github.com/maincold2/Compact-3DGS)** - Compact 3D Gaussian representation for radiance field via learnable masking and codebooks.
- **[Reduced 3DGS](https://github.com/graphdeco-inria/reduced-3dgs)** - Reducing the memory footprint of 3D Gaussian splatting.
- **[EAGLES](https://github.com/Sharath-girish/efficientgaussian)** - Efficient accelerated 3D Gaussians with lightweight encodings.
- **[HAC](https://github.com/YihangChen-ee/HAC)** - Hash-grid assisted context for 3D Gaussian splatting compression (ECCV 2024).
- **[HAC++](https://github.com/YihangChen-ee/HAC-plus)** - Towards 100x compression of 3D Gaussian splatting (TPAMI 2025).
- **[FCGS](https://github.com/YihangChen-ee/FCGS)** - Fast feedforward 3D Gaussian splatting compression (ICLR 2025).
- **[GSCodec Studio](https://github.com/JasonLSC/GSCodec_Studio)** - Open source framework for Gaussian splat compression research.
- **[NeuralGS](https://github.com/PKU-YuanGroup/NeuralGS)** - Bridges neural fields and 3DGS for compact encoding (AAAI 2026).
- **[Mini-Splatting](https://github.com/fatPeter/mini-splatting)** - Represents scenes with a constrained number of Gaussians.
- **[3dgs-compression-survey](https://github.com/w-m/3dgs-compression-survey)** - Open survey on 3D Gaussian splatting compression methods.
- **[GGSC](https://github.com/Qi-Yangsjtu/GGSC)** - Benchmark for Gaussian splatting compression and quality assessment.
- **[3dgsconverter](https://github.com/francescofugazzi/3dgsconverter)** - Python CLI for converting and processing 3DGS files, including format and color conversions.
- **[gsbox](https://github.com/gotoeasy/gsbox)** - Cross-platform command-line tool for converting 3DGS files between formats.
- **[tinyply](https://github.com/ddiakopoulos/tinyply)** - Lightweight C++17 PLY importer and exporter, handy for reading splat files.

## Quality, Anti-Aliasing and Robustness

Better fidelity: alias-free rendering, densification, sparse views, blur, exposure and real-world capture problems.

- **[Mip-Splatting](https://github.com/autonomousvision/mip-splatting)** - Alias-free 3D Gaussian splatting that fixes artifacts when zooming (CVPR 2024 Best Student Paper).
- **[Analytic-Splatting](https://github.com/lzhnb/Analytic-Splatting)** - Anti-aliased 3DGS via analytic integration of the pixel window.
- **[StopThePop](https://github.com/r4dl/StopThePop)** - Sorted Gaussian splatting for view-consistent real-time rendering.
- **[AbsGS](https://github.com/ty424/AbsGS)** - Recovering fine details in 3D Gaussian splatting through homodirectional gradients.
- **[Pixel-GS](https://github.com/zhengzhang01/Pixel-GS)** - Density control with pixel-aware gradient for 3DGS.
- **[GaussianPro](https://github.com/kcheng1021/GaussianPro)** - 3DGS with progressive propagation for better densification (ICML 2024).
- **[RAIN-GS](https://github.com/cvlab-kaist/RAIN-GS)** - Relaxing accurate initialization constraint for 3DGS with random starting points.
- **[DropGaussian](https://github.com/DCVL-3D/DropGaussian_release)** - Structural regularization for sparse-input Gaussian splatting.
- **[FSGS](https://github.com/VITA-Group/FSGS)** - Real-time few-shot view synthesis using Gaussian splatting.
- **[Depth-Regularized Optimization](https://github.com/robot0321/DepthRegularizedGS)** - Depth-regularized optimization for 3D Gaussian splatting in few-shot image settings.
- **[CoR-GS](https://github.com/jiaw-z/CoR-GS)** - Sparse-view 3D Gaussian splatting via co-regularization.
- **[Difix3D+](https://github.com/nv-tlabs/Difix3D)** - Improves 3D reconstructions with a single-step diffusion model (CVPR 2025 Oral).
- **[GSFixer](https://github.com/GVCLab/GSFixer)** - Improves 3DGS with reference-guided video diffusion priors.
- **[GSFix3D](https://github.com/GSFix3D/GSFix3D)** - Diffusion-guided repair of novel views in Gaussian splatting.
- **[SplatFormer](https://github.com/ChenYutongTHU/SplatFormer)** - Point transformer for robust 3DGS under out-of-distribution views (ICLR 2025).
- **[Deblur-GS](https://github.com/Chaphlagical/Deblur-GS)** - 3D Gaussian splatting from camera motion blurred images (I3D 2024).
- **[BAD-Gaussians](https://github.com/WU-CVGL/BAD-Gaussians)** - Bundle adjusted deblur Gaussian splatting.
- **[3dgs-deblur](https://github.com/SpectacularAI/3dgs-deblur)** - Gaussian splatting on the move: blur and rolling shutter compensation for natural camera motion.
- **[HDR-GS](https://github.com/caiyuanhao1998/HDR-GS)** - Efficient high dynamic range novel view synthesis at 1000x speed.
- **[Luminance-GS](https://github.com/cuiziteng/Luminance-GS)** - Adapts 3DGS to challenging lighting conditions (CVPR 2025).
- **[Fisheye-GS](https://github.com/zmliao/Fisheye-GS)** - 3D Gaussian splatting on fisheye cameras.
- **[Self-Cali-GS](https://github.com/denghilbert/Self-Cali-GS)** - Self-calibrating Gaussian splatting for large field-of-view reconstruction.
- **[VRSplat](https://github.com/Cekavis/VRSplat)** - Fast and robust Gaussian splatting for virtual reality.
- **[HTGS](https://github.com/nerficg-project/HTGS)** - Efficient perspective-correct 3D Gaussian splatting using hybrid transparency.
- **[3DGEER](https://github.com/boschresearch/3dgeer)** - Exact and efficient volumetric rendering with 3D Gaussians (ICLR 2026).
- **[GES](https://github.com/ajhamdi/ges-splatting)** - Generalized exponential splatting for efficient radiance field rendering.
- **[Water-Splatting](https://github.com/water-splatting/water-splatting)** - Fast underwater 3D scene reconstruction using Gaussian splatting.
- **[Mobile-GS](https://github.com/xiaobiaodu/Mobile-GS)** - Real-time Gaussian splatting for mobile devices (ICLR 2026).
- **[FlashSplat](https://github.com/florinshen/FlashSplat)** - 2D to 3D Gaussian splatting segmentation solved optimally.
- **[Gaussian-Splatting-Monitor](https://github.com/RongLiu-Leo/Gaussian-Splatting-Monitor)** - Monitors extra real-time viewable properties of Gaussian splatting during training.

## Reflections, Relighting and Appearance

Specular and reflective surfaces, material decomposition and relightable splats.

- **[Relightable 3D Gaussian](https://github.com/NJU-3DV/Relightable3DGaussian)** - Real-time point cloud relighting with BRDF decomposition and ray tracing (ECCV 2024).
- **[GaussianShader](https://github.com/Asparagus15/GaussianShader)** - 3D Gaussian splatting with shading functions for reflective surfaces.
- **[3DGS-DR](https://github.com/gapszju/3DGS-DR)** - 3D Gaussian splatting with deferred reflection.
- **[Spec-Gaussian](https://github.com/ingra14m/Specular-Gaussians)** - Anisotropic view-dependent appearance for 3D Gaussian splatting (NeurIPS 2024).
- **[EnvGS](https://github.com/zju3dv/EnvGS)** - Modeling view-dependent appearance with environment Gaussians (CVPR 2025).
- **[Ref-GS](https://github.com/YoujiaZhang/Ref-GS)** - Directional factorization for 2D Gaussian splatting.
- **[Reflective Gaussian Splatting](https://github.com/LogosIntelligenceLab/ref-gaussian)** - Reflective Gaussian splatting (ICLR 2025).
- **[IRGS](https://github.com/LogosIntelligenceLab/IRGS)** - Inter-reflective Gaussian splatting with 2D Gaussian ray tracing (CVPR 2025).
- **[GS^3](https://github.com/gsrelight/gs-relight)** - Efficient relightable 3D Gaussians with triple splatting (SIGGRAPH Asia 2024).
- **[BiGS](https://github.com/desmondlzy/bigs)** - Bidirectional primitives for relightable 3D Gaussian splatting.
- **[SSS-GS](https://github.com/cgtuebingen/SSS-GS)** - Subsurface scattering for Gaussian splatting.
- **[Texture-GS](https://github.com/slothfulxtx/Texture-GS)** - Disentangles geometry and texture for editable 3D Gaussian splatting.
- **[StarlightGS](https://github.com/CoSTAR-National-Lab/starlightgs)** - Unreal Engine plugin for relighting Gaussian splats.

## Mesh and Surface Extraction

Getting watertight meshes, depth and normals out of Gaussians.

- **[SuGaR](https://github.com/Anttwo/SuGaR)** - Surface-aligned Gaussian splatting for efficient 3D mesh reconstruction (CVPR 2024).
- **[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting)** - Flat 2D Gaussian surfels for geometrically accurate radiance fields (SIGGRAPH 2024).
- **[diff-surfel-rasterization](https://github.com/hbb1/diff-surfel-rasterization)** - Differentiable surfel rasterizer used in the 2DGS project.
- **[Gaussian Opacity Fields](https://github.com/autonomousvision/gaussian-opacity-fields)** - Efficient adaptive surface reconstruction in unbounded scenes (SIGGRAPH Asia 2024).
- **[MILo](https://github.com/Anttwo/MILo)** - Mesh-in-the-loop Gaussian splatting for detailed, efficient surface reconstruction (SIGGRAPH Asia 2025).
- **[Gaussian Frosting](https://github.com/Anttwo/Frosting)** - Editable complex radiance fields with real-time rendering (ECCV 2024 Oral).
- **[MAtCha](https://github.com/Anttwo/MAtCha)** - Gaussians with sparse-view surface reconstruction via charts (CVPR 2025 Spotlight).
- **[PGSR](https://github.com/zju3dv/PGSR)** - Planar-based Gaussian splatting for efficient, high-fidelity surface reconstruction.
- **[RaDe-GS](https://github.com/HKUST-SAIL/RaDe-GS)** - Rasterizing depth in Gaussian splatting.
- **[Geometry-Grounded Gaussian Splatting](https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids)** - Geometry-grounded Gaussian splatting with stochastic solids.
- **[TrimGS](https://github.com/YuxueYang1204/TrimGS)** - Trims 3D Gaussians for accurate geometry representation.
- **[GS2Mesh](https://github.com/yanivw12/gs2mesh)** - Couples Gaussian splatting with stereo to extract meshes (ECCV 2024).
- **[DN-Splatter](https://github.com/maturk/dn-splatter)** - Depth and normal priors for Gaussian splatting and meshing, with AGS-Mesh.
- **[Gaussian Mesh Splatting](https://github.com/waczjoan/gaussian-mesh-splatting)** - Mesh-based adapting and modification of Gaussian splatting.
- **[VCR-GauS](https://github.com/HLinChen/VCR-GauS)** - View-consistent depth-normal regularizer for Gaussian surface reconstruction (NeurIPS 2024).
- **[GausSurf](https://github.com/jiepengwang/GausSurf)** - Geometry-guided 3D Gaussian splatting for surface reconstruction.
- **[GS-Pull](https://github.com/wen-yuan-zhang/GS-Pull)** - Neural signed distance function inference through Gaussian splatting.
- **[QGS](https://github.com/will-zzy/QGS)** - Quadratic Gaussian splatting for high-quality surface reconstruction (ICCV 2025).
- **[PlanarGS](https://github.com/SJTU-ViSYS-team/PlanarGS)** - High-fidelity indoor 3D Gaussian splatting guided by vision-language planar priors.
- **[G4Splat](https://github.com/DaLi-Jack/G4Splat)** - Geometry-guided Gaussian splatting with generative priors (ICLR 2026).
- **[GS-SR](https://github.com/yanxian-ll/GS-SR)** - Gaussian splatting for surface reconstruction.
- **[2.5D Gaussian Splatting](https://github.com/hugoycj/2.5d-gaussian-splatting)** - Unofficial 2DGS implementation built on GauStudio.
- **[mesh2splat](https://github.com/electronicarts/mesh2splat)** - Fast mesh to 3D Gaussian splat conversion.
- **[3DGS-to-PC](https://github.com/Lewis-Stuart-11/3DGS-to-PC)** - Converts 3D Gaussian splats into dense point clouds.

## Generative 3DGS

Text-to-3D, image-to-3D and world generation that output Gaussians.

- **[DreamGaussian](https://github.com/dreamgaussian/dreamgaussian)** - Generative Gaussian splatting for efficient 3D content creation (ICLR 2024 Oral).
- **[GSGEN](https://github.com/gsgen3d/gsgen)** - Text-to-3D using Gaussian splatting (CVPR 2024).
- **[GaussianDreamer](https://github.com/hustvl/GaussianDreamer)** - Fast generation from text to 3D Gaussians by bridging 2D and 3D diffusion models.
- **[GaussianDreamerPro](https://github.com/hustvl/GaussianDreamerPro)** - Text to manipulable 3D Gaussians with highly enhanced quality.
- **[LucidDreamer](https://github.com/luciddreamer-cvlab/LucidDreamer)** - Domain-free generation of 3D Gaussian splatting scenes.
- **[LGM](https://github.com/3DTopia/LGM)** - Large multi-view Gaussian model for high-resolution 3D content creation (ECCV 2024 Oral).
- **[DiffSplat](https://github.com/chenguolin/DiffSplat)** - Repurposes image diffusion models for scalable Gaussian splat generation (ICLR 2025).
- **[GaussianCube](https://github.com/GaussianCube/GaussianCube)** - Structured and explicit radiance representation for 3D generative modeling (NeurIPS 2024).
- **[DiffGS](https://github.com/weiqi-zhang/DiffGS)** - Functional Gaussian splatting diffusion (NeurIPS 2024).
- **[TriplaneGaussian](https://github.com/VAST-AI-Research/TriplaneGaussian)** - Hybrid representation for single-view 3D reconstruction.
- **[TripoSplat](https://github.com/VAST-AI-Research/TripoSplat)** - Converts a single 2D image into high-quality 3D Gaussian splats.
- **[Open-DiffusionGS](https://github.com/caiyuanhao1998/Open-DiffusionGS)** - Bakes Gaussian splatting into a diffusion denoiser for fast single-stage image-to-3D generation.
- **[Director3D](https://github.com/imlixinyang/Director3D)** - Real-world camera trajectory and 3D scene generation from text.
- **[GALA3D](https://github.com/VDIGPKU/GALA3D)** - Text-to-3D complex scene generation via layout-guided generative Gaussian splatting.
- **[DreamScene](https://github.com/DreamScene-Project/DreamScene)** - 3D Gaussian-based text-to-3D scene generation (ECCV 2024).
- **[GaussianObject](https://github.com/chensjtu/GaussianObject)** - High-quality 3D object reconstruction from four views with Gaussian splatting.
- **[Gamba](https://github.com/SkyworkAI/Gamba)** - Marries Gaussian splatting with Mamba for single-view 3D reconstruction.
- **[WorldExplorer](https://github.com/mschneider456/worldexplorer)** - Towards generating fully navigable 3D scenes (SIGGRAPH Asia 2025).
- **[WorldMesh](https://github.com/mschneider456/worldmesh)** - Generates navigable multi-room 3D scenes with mesh-conditioned image diffusion.
- **[HoloTime](https://github.com/PKU-YuanGroup/HoloTime)** - Taming video diffusion models for panoramic 4D scene generation.
- **[PanoDreamer](https://github.com/avinashpaliwal/PanoDreamer)** - Optimization-based single image to 360 3D scene.
- **[SplatFlow](https://github.com/gohyojun15/SplatFlow)** - Multi-view rectified flow for 3D Gaussian splatting synthesis.
- **[ViewExtrapolator](https://github.com/Kunhao-Liu/ViewExtrapolator)** - Novel view extrapolation with video diffusion priors.
- **[Lyra](https://github.com/nv-tlabs/lyra)** - Generative 3D scene reconstruction via video diffusion model self-distillation.
- **[GEN3C](https://github.com/nv-tlabs/GEN3C)** - 3D-informed world-consistent video generation with precise camera control.
- **[HunyuanWorld 1.0](https://github.com/Tencent-Hunyuan/HunyuanWorld-1.0)** - Generates explorable and simulatable 3D worlds from text or images.
- **[HunyuanWorld-Voyager](https://github.com/Tencent-Hunyuan/HunyuanWorld-Voyager)** - Video diffusion with world cache for long-range, world-consistent 3D scene exploration.
- **[threestudio-3dgs](https://github.com/DSaurus/threestudio-3dgs)** - 3D Gaussian splatting extension for threestudio.
- **[Awesome-Text-to-3D](https://github.com/yyeboah/Awesome-Text-to-3D)** - Curated list of text-to-3D and diffusion-to-3D works.
- **[Awesome-3D-AIGC](https://github.com/mdyao/Awesome-3D-AIGC)** - Curated list of papers and open source resources for 3D AI-generated content.

## Editing, Segmentation and Semantics

Selecting, editing, relabeling and querying Gaussians with language and foundation models.

- **[GaussianEditor](https://github.com/buaacyw/GaussianEditor)** - Swift and controllable 3D editing with Gaussian splatting (CVPR 2024).
- **[SegAnyGaussians (SAGA)](https://github.com/Jumpat/SegAnyGAussians)** - Segment any 3D Gaussians in real time (AAAI 2025).
- **[LangSplat](https://github.com/minghanqin/LangSplat)** - 3D language Gaussian splatting for open-vocabulary queries (CVPR 2024 Highlight).
- **[LangSplatV2](https://github.com/ZhaoYujie2002/LangSplatV2)** - High-dimensional 3D language Gaussian splatting at 450+ FPS.
- **[Feature 3DGS](https://github.com/ShijieZhou-UCLA/feature-3dgs)** - Supercharges 3D Gaussian splatting to enable distilled feature fields.
- **[GaussCtrl](https://github.com/ActiveVisionLab/gaussctrl)** - Multi-view consistent text-driven 3D Gaussian splatting editing.
- **[3DitScene](https://github.com/zqh0253/3DitScene)** - Editing any scene via language-guided disentangled Gaussian splatting.
- **[Mani-GS](https://github.com/gaoxiangjun/Mani-GS)** - Gaussian splatting manipulation with triangular meshes.
- **[Drag Your Gaussian](https://github.com/Quyans/Drag-Your-Gaussian)** - Effective drag-based editing with score distillation for 3D Gaussian splatting.
- **[StyleGaussian](https://github.com/Kunhao-Liu/StyleGaussian)** - Instant 3D style transfer with Gaussian splatting.
- **[VcEdit](https://github.com/Yuxuan-W/VcEdit)** - View-consistent 3D editing with Gaussian splatting.
- **[Unified-Lift](https://github.com/Runsong123/Unified-Lift)** - End-to-end 2D to 3D scene segmentation with Gaussians (CVPR 2025).
- **[Segment-then-Splat](https://github.com/luyr/Segment-then-Splat)** - Unified 3D open-vocabulary segmentation via Gaussian splatting.
- **[InstaScene](https://github.com/zju3dv/InstaScene)** - Towards complete 3D instance decomposition and reconstruction from cluttered scenes.
- **[ReferSplat](https://github.com/heshuting555/ReferSplat)** - Referring segmentation in 3D Gaussian splatting (ICML 2025 Oral).
- **[LaGa](https://github.com/SJTU-DeepVisionLab/LaGa)** - Tackling view-dependent semantics in 3D language Gaussian splatting.
- **[Semantic Gaussians](https://github.com/sharinka0715/semantic-gaussians)** - Open-vocabulary scene understanding with 3D Gaussian splatting.
- **[SceneSplat](https://github.com/unique1i/SceneSplat)** - Gaussian splatting-based scene understanding with vision-language pretraining (ICCV 2025 Oral).
- **[SceneSplat Benchmark](https://github.com/GaussianWorld/SceneSplat_Benchmark)** - Large dataset and benchmark for scene understanding with Gaussian splats.
- **[3DGS-DET](https://github.com/yangcaoai/3DGS-DET)** - Empowers 3D object detection with Gaussian splatting.
- **[SA4D](https://github.com/jsxzs/SA4D)** - Segment any 4D Gaussians.
- **[Splatshop](https://github.com/m-schuetz/Splatshop)** - Interactive editing of Gaussian splatting models.
- **[SuperSplat](https://github.com/playcanvas/supersplat)** - Browser-based 3D Gaussian splat editor for cleaning, cropping and publishing scenes.
- **[Awesome-3DGS-Applications](https://github.com/heshuting555/Awesome-3DGS-Applications)** - Survey of 3DGS applications: segmentation, editing and generation.

## Humans, Avatars and Medical

Animatable bodies and heads, talking faces and surgical scene reconstruction.

- **[GauHuman](https://github.com/skhu101/GauHuman)** - Articulated Gaussian splatting from monocular human videos (CVPR 2024).
- **[3DGS-Avatar](https://github.com/mikeqzy/3dgs-avatar-release)** - Animatable avatars via deformable 3D Gaussian splatting.
- **[Animatable Gaussians](https://github.com/lizhe00/AnimatableGaussians)** - Learning pose-dependent Gaussian maps for high-fidelity human avatars (CVPR 2024).
- **[HUGS](https://github.com/apple-aiml-research/ml-hugs)** - Human Gaussian splats for animatable humans in scenes (CVPR 2024).
- **[Human101](https://github.com/longxiang-ai/Human101)** - Trains 100+ FPS human Gaussians in 100 seconds.
- **[HumanSplat](https://github.com/humansplat/humansplat)** - Generalizable single-image human Gaussian splatting.
- **[HumanGaussian](https://github.com/alvinliu0/HumanGaussian)** - Text-driven 3D human generation with Gaussian splatting.
- **[Gaussian Haircut](https://github.com/eth-ait/GaussianHaircut)** - Human hair reconstruction with strand-aligned 3D Gaussians.
- **[GaussianTalker](https://github.com/cvlab-kaist/GaussianTalker)** - Real-time high-fidelity talking head synthesis with 3D Gaussian splatting.
- **[TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian)** - Structure-persistent 3D talking head synthesis (ECCV 2024).
- **[FATE](https://github.com/zjwfufu/FateAvatar)** - Full-head Gaussian avatar with textural editing from monocular video (CVPR 2025).
- **[HeadStudio](https://github.com/ZhenglinZhou/HeadStudio)** - Text to animatable head avatars with 3D Gaussian splatting.
- **[CGS-GAN](https://github.com/fraunhoferhhi/cgs-gan)** - Creates 3DGS heads from latent vectors (NeurIPS 2025).
- **[EndoGaussian](https://github.com/CUHK-AIM-Group/EndoGaussian)** - Real-time Gaussian splatting for dynamic endoscopic scene reconstruction.
- **[EndoGS](https://github.com/HKU-MedAI/EndoGS)** - Deformable endoscopic tissue reconstruction with Gaussian splatting.
- **[Awesome 3DGS Avatar](https://github.com/CzJamesZhao/awesome-3dgs-avatar)** - Curated list for 3DGS avatars: papers, code, datasets and demos.

## Web Viewers and Renderers

Render splats in the browser with WebGL and WebGPU.

- **[Spark](https://github.com/sparkjsdev/spark)** - Advanced 3D Gaussian splatting renderer for three.js.
- **[GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D)** - Three.js-based implementation of 3D Gaussian splatting.
- **[splat (antimatter15)](https://github.com/antimatter15/splat)** - Minimal WebGL 3D Gaussian splat viewer that introduced the .splat format.
- **[gsplat.js](https://github.com/huggingface/gsplat.js)** - JavaScript Gaussian splatting library from Hugging Face.
- **[SuperSplat Viewer](https://github.com/playcanvas/supersplat-viewer)** - User-friendly, high-performance viewer for 3D Gaussian splats.
- **[PlayCanvas Engine](https://github.com/playcanvas/engine)** - Open source web graphics engine on WebGPU and WebGL2 with native Gaussian splat support.
- **[PlayCanvas Model Viewer](https://github.com/playcanvas/model-viewer)** - Viewer for glTF models and 3D Gaussian splats.
- **[web-splat](https://github.com/KeKsBoTer/web-splat)** - 3D Gaussian splatting renderer in Rust and WebGPU.
- **[Reall3dViewer](https://github.com/reall3d-com/Reall3dViewer)** - 3DGS viewer built on Three.js with fast loading and large-scene support.
- **[Gaussian-Splat-Lite](https://github.com/WilliamLiu-1997/Gaussian-Splat-Lite)** - High-performance 3DGS renderer for Three.js with level-of-detail support.
- **[gaussian-splatting-web](https://github.com/cvlab-epfl/gaussian-splatting-web)** - Real-time Gaussian splatting in the browser.
- **[Gaussian-Splatting-WebGL](https://github.com/kishimisu/Gaussian-Splatting-WebGL)** - 3D Gaussian splatting renderer for WebGL.
- **[gaussian-splatting-webgpu](https://github.com/MarcusAndreasSvensson/gaussian-splatting-webgpu)** - WebGPU Gaussian splatting renderer.
- **[aholo-viewer](https://github.com/manycoretech/aholo-viewer)** - High-performance 3DGS renderer.
- **[Gauzilla](https://github.com/BladeTransformerLLC/gauzilla)** - 3D Gaussian splatting renderer written in Rust for the web and desktop.
- **[aframe-gaussian-splatting](https://github.com/quadjr/aframe-gaussian-splatting)** - A-Frame component for 3D Gaussian splats in WebXR.
- **[Visionary](https://github.com/Visionary-Laboratory/visionary)** - WebGPU-powered platform for rendering 3DGS and world models in the browser.
- **[luma-web-examples](https://github.com/lumalabs/luma-web-examples)** - Examples for embedding Luma captures in the web.

## Desktop, Mobile and VR Viewers

Native renderers and viewers for desktop GPUs, Apple devices, Android and headsets.

- **[splatviz](https://github.com/Florian-Barthel/splatviz)** - Interactive Python viewer for real-time editing and analysis of 3D Gaussian splats.
- **[GaussianSplattingViewer](https://github.com/limacv/GaussianSplattingViewer)** - Tiny Python/OpenGL Gaussian splatting viewer.
- **[3DGS.cpp](https://github.com/shg8/3DGS.cpp)** - Cross-platform, high-performance Vulkan Compute renderer for Gaussian splatting.
- **[vkgs](https://github.com/jaesung-cs/vkgs)** - Vulkan-based Gaussian splatting viewer with Python bindings.
- **[vk_gaussian_splatting](https://github.com/nvpro-samples/vk_gaussian_splatting)** - NVIDIA sample with several rendering methods for 3DGS in Vulkan.
- **[splatapult](https://github.com/hyperlogic/splatapult)** - 3D Gaussian splatting renderer in C++ and OpenGL with VR support.
- **[MetalSplatter](https://github.com/scier/MetalSplatter)** - Renders Gaussian splats with Metal on iOS, macOS and visionOS.
- **[metal-splats](https://github.com/laanlabs/metal-splats)** - Toy iOS and Metal AR Gaussian splat renderer.
- **[Tortuise](https://github.com/buildoak/tortuise)** - Gaussian splats in your terminal.
- **[Splatviewer_VR_Android](https://github.com/Enndee/Splatviewer_VR_Android)** - Standalone Gaussian splat viewer for Android VR headsets such as Meta Quest.
- **[splatkit](https://github.com/Xget7/splatkit)** - Real-time Gaussian splatting SDKs for Android/Vulkan, iOS/Metal and React Native.
- **[VRChatGaussianSplatting](https://github.com/MichaelMoroz/VRChatGaussianSplatting)** - Gaussian splat rendering in VRChat worlds.

## Game Engines and 3D Software

Plugins that bring splats into Unity, Unreal, Godot, Bevy, Blender, Houdini and Omniverse.

- **[UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting)** - Gaussian splatting visualization for Unity, with a toy training-free import flow.
- **[SplatVFX](https://github.com/keijiro/SplatVFX)** - 3D Gaussian splatting with Unity VFX Graph.
- **[Unity-VR-Gaussian-Splatting](https://github.com/ninjamode/Unity-VR-Gaussian-Splatting)** - VR-capable version of Gaussian splatting for Unity.
- **[gsplat-unity](https://github.com/wuyize25/gsplat-unity)** - Unity package for rendering 3D Gaussian splatting.
- **[GaussianSplattingVRViewerUnity](https://github.com/clarte53/GaussianSplattingVRViewerUnity)** - VR viewer for Gaussian splatting models built as a native Unity plugin.
- **[UnityGaussianCapture](https://github.com/KillianCartelier/UnityGaussianCapture)** - Unity editor tool that captures views of a scene for Gaussian splat training.
- **[GaussianSplattingForUnrealEngine](https://github.com/Italink/GaussianSplattingForUnrealEngine)** - Unreal Engine plugin that converts and renders Gaussian splats.
- **[LCC-3DGS-Unreal-Plugin](https://github.com/xgrids/LCC-3DGS-Unreal-Plugin)** - Unreal Engine 5 plugin for rendering large 3DGS scenes.
- **[YaGS](https://github.com/yandex/yags)** - Yet another Gaussian splatting plugin for Unreal Engine.
- **[unreal-splat](https://github.com/JI20/unreal-splat)** - 3D Gaussian splatting rendering plugin for Unreal Engine.
- **[MLS Labs Gaussian Splatting Renderer](https://github.com/mlslabs/MLSLabsGaussianSplattingRenderer-UE)** - High-performance Unreal Engine 5 plugin for Gaussian splat rendering.
- **[godot-gaussian-splatting (haztro)](https://github.com/haztro/godot-gaussian-splatting)** - Gaussian splatting renderer for the Godot Engine.
- **[GodotGaussianSplatting](https://github.com/2Retr0/GodotGaussianSplatting)** - Compute-based Gaussian splatting rasterizer implemented in Godot.
- **[godot-gaussian-splatting (GDGS)](https://github.com/ReconWorldLab/godot-gaussian-splatting)** - Real-time 3DGS rendering for Godot.
- **[bevy_gaussian_splatting](https://github.com/mosure/bevy_gaussian_splatting)** - Gaussian splatting render pipeline plugin for the Bevy game engine.
- **[3DGS Render by KIRI Engine](https://github.com/Kiri-Innovation/3dgs-render-blender-addon)** - Blender add-on to import, edit and render 3DGS scenes.
- **[gaussian-splatting-blender-addon](https://github.com/ReshotAI/gaussian-splatting-blender-addon)** - Blender add-on for importing and rendering Gaussian splats.
- **[Gauss Cannon](https://github.com/warpgatelabs/gauss-cannon)** - Blender-based utilities for Gaussian splat generation.
- **[Blender 3DGS/4DGS Viewer Node](https://github.com/mediastormDev/Blender-3DGS-4DGS-Viewer-Node)** - Lightweight node for inspecting Gaussian data and designing camera motion in Blender.
- **[SuperSplat Blender extension](https://github.com/playcanvas/supersplat-blender-extension)** - Imports SuperSplat scenes and publishes splats from Blender.
- **[SuGaR Frosting Blender add-on](https://github.com/Anttwo/sugar_frosting_blender_addon)** - Blender add-on for editing scenes reconstructed with SuGaR and Frosting.
- **[LichtFeld Blender plugin](https://github.com/MrNeRF/lichtfeld-blender-plugin)** - Train Gaussian splats from a Blender scene using LichtFeld.
- **[GSOPs](https://github.com/cgnomads/GSOPs)** - Gaussian splatting operators for SideFX Houdini.
- **[BlenderNeRF](https://github.com/maximeraafat/BlenderNeRF)** - Creates NeRF and Gaussian splatting datasets inside Blender.

## Capture Pipelines, Converters and Tools

Everything between a camera and a published splat: capture, preprocessing, workflows and small utilities.

- **[gaussian-splatting-colab](https://github.com/camenduru/gaussian-splatting-colab)** - Colab notebook to train 3D Gaussian splats in the cloud.
- **[OOOSplat](https://github.com/ooolabdev/ooosplat)** - Local desktop app that turns videos and images into 3D Gaussian splats in one click.
- **[CorbeauSplat](https://github.com/freddewitt/CorbeauSplat)** - All-in-one Gaussian splatting automation for macOS.
- **[SplatReady](https://github.com/jacobvanbeets/SplatReady)** - LichtFeld Studio plugin that converts video into COLMAP datasets ready for training.
- **[360Extractor](https://github.com/nicolasdiolez/360Extractor)** - Desktop app that extracts and prepares frames from 360 video for reconstruction.
- **[Splatline](https://github.com/jaskirat1616/Splatline)** - Converts videos and photos to interactive 3D scenes using several Gaussian splatting backends.
- **[splat-to-model](https://github.com/hinderling/splat-to-model)** - End-to-end workflow and template for turning Gaussian splats into 3D-printable models.
- **[Gaussian-Render-Capture](https://github.com/virtualrepublic/Gaussian-Render-Capture)** - Blender add-on that renders a model into a COLMAP capture ready for training.
- **[gaussian-splat-to-blender-nodes](https://github.com/gokayfem/gaussian-splat-to-blender-nodes)** - Agent skill and toolkit for reconstructing splats into Blender node setups.
- **[Open Source 3D Reconstruction Toolbox for Gaussian Splats on AWS](https://github.com/aws-solutions-library-samples/guidance-for-open-source-3d-reconstruction-toolbox-for-gaussian-splats-on-aws)** - AWS guidance for running a splat reconstruction pipeline in the cloud.
- **[DIVSHOT](https://github.com/fenghuayumo/DIVSHOT)** - Client training platform for 3D Gaussian splats.
- **[QuestRoomScan](https://github.com/genesisinteractive/QuestRoomScan)** - Open source room scanner for Meta Quest 3 with real-time texturing.
- **[splat-repair](https://github.com/NicolasDrum/splat-repair)** - Editor for Gaussian splats with a repair brush: paint over damaged areas to fix them.

## Hugging Face

Models, Spaces, datasets and papers on the Hugging Face Hub. Gated or restricted repositories are marked.


### Models

- **[facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B)** - Weights of VGGT, the feed-forward model that predicts cameras, depth and point maps from images.
- **[facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega)** - Newer VGGT-Ω feed-forward camera and depth reconstruction model from Oxford VGG and Meta AI (gated access).
- **[nvidia/vgg-ttt](https://huggingface.co/nvidia/vgg-ttt)** - VGG-T³, offline feed-forward 3D reconstruction at scale, built on VGGT-1B.
- **[naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt)** - DUSt3R checkpoint for dense pointmaps from unposed image pairs.
- **[naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric)** - MASt3R checkpoint with metric pointmaps and dense matching features.
- **[kvuong2711/checkpoint-aerial-mast3r](https://huggingface.co/kvuong2711/checkpoint-aerial-mast3r)** - MASt3R fine-tuned on aerial-ground data (AerialMegaDepth) for drone-to-ground reconstruction.
- **[depth-anything/DA3-LARGE](https://huggingface.co/depth-anything/DA3-LARGE)** - Depth Anything 3 large checkpoint for multi-view depth and camera pose estimation (non-commercial license).
- **[apple/Sharp](https://huggingface.co/apple/Sharp)** - Apple's SHARP model that turns a single image into 3D Gaussians in under a second (Apple research license).
- **[szymanowiczs/splatter-image-v1](https://huggingface.co/szymanowiczs/splatter-image-v1)** - Splatter Image checkpoints for single-view Gaussian reconstruction.
- **[brandonsmart/splatt3r_v1.0](https://huggingface.co/brandonsmart/splatt3r_v1.0)** - Splatt3R checkpoint for zero-shot Gaussian splatting from uncalibrated image pairs.
- **[ashawkey/LGM](https://huggingface.co/ashawkey/LGM)** - Large Multi-View Gaussian Model checkpoints for text- and image-to-3D.

### Spaces

- **[facebook/vggt](https://huggingface.co/spaces/facebook/vggt)** - Interactive VGGT demo that reconstructs a scene from your images or video.
- **[facebook/vggt-omega](https://huggingface.co/spaces/facebook/vggt-omega)** - Demo for VGGT-Ω 3D reconstruction from images or video.
- **[naver/MASt3R](https://huggingface.co/spaces/naver/MASt3R)** - Official MASt3R demo for image matching and 3D reconstruction.
- **[ostapient/mast3r-3dgs](https://huggingface.co/spaces/ostapient/mast3r-3dgs)** - Runs MASt3R and Gaussian splatting together on uploaded photos.
- **[pablovela5620/instant-splat](https://huggingface.co/spaces/pablovela5620/instant-splat)** - InstantSplat demo for sparse-view Gaussian splatting.
- **[brandonsmart/splatt3r](https://huggingface.co/spaces/brandonsmart/splatt3r)** - Official Splatt3R demo: Gaussian splats from two uncalibrated photos.
- **[szymanowiczs/splatter_image](https://huggingface.co/spaces/szymanowiczs/splatter_image)** - Splatter Image demo for single-image 3D.
- **[justinmeans/DA3-GaussianSplat](https://huggingface.co/spaces/justinmeans/DA3-GaussianSplat)** - Depth Anything 3 with an interactive 3DGS viewer, PLY export and WebXR support.
- **[yslan/GaussianAnything-AIGC3D](https://huggingface.co/spaces/yslan/GaussianAnything-AIGC3D)** - GaussianAnything demo for 3D asset generation.
- **[hzxie/gaussian-city](https://huggingface.co/spaces/hzxie/gaussian-city)** - GaussianCity demo that generates 3D cities in seconds.
- **[ritianyu/SplatAnything](https://huggingface.co/spaces/ritianyu/SplatAnything)** - SplatAnything demo for Gaussian splat creation.
- **[dylanebert/splat-to-mesh](https://huggingface.co/spaces/dylanebert/splat-to-mesh)** - Converts a Gaussian splat into a mesh.
- **[dylanebert/ply-to-splat](https://huggingface.co/spaces/dylanebert/ply-to-splat)** - Converts PLY Gaussian splat files to the web-friendly .splat format.
- **[dylanebert/4DGS-demo](https://huggingface.co/spaces/dylanebert/4DGS-demo)** - Browser demo of 4D Gaussian splatting with gsplat.js.
- **[dylanebert/LGM-mini](https://huggingface.co/spaces/dylanebert/LGM-mini)** - Lightweight LGM demo for generating Gaussians from an image.
- **[cakewalk/splat](https://huggingface.co/spaces/cakewalk/splat)** - Static WebGL Gaussian splat viewer.
- **[pearsonkyle/Gaussian-Splat-Viewer](https://huggingface.co/spaces/pearsonkyle/Gaussian-Splat-Viewer)** - Browser viewer for Gaussian splat files.
- **[blanchon/gaussian-splatting-kit](https://huggingface.co/spaces/blanchon/gaussian-splatting-kit)** - CUDA toolbox bundling ffmpeg, COLMAP and Gaussian splatting training in one Space.
- **[GDAOSU/3dgs_measurement_tool](https://huggingface.co/spaces/GDAOSU/3dgs_measurement_tool)** - Demo app for point measurement on 3DGS scenes, useful for survey work.

### Datasets

- **[GaussianWorld/scene_splat_7k](https://huggingface.co/datasets/GaussianWorld/scene_splat_7k)** - SceneSplat-7K: indoor scenes reconstructed as Gaussian splats (gated).
- **[GaussianWorld/scene_splat_49k](https://huggingface.co/datasets/GaussianWorld/scene_splat_49k)** - SceneSplat-49K: a larger collection of Gaussian splat scenes (gated).
- **[GaussianWorld/scannetpp_v2_mcmc_3dgs](https://huggingface.co/datasets/GaussianWorld/scannetpp_v2_mcmc_3dgs)** - ScanNet++ v2 scenes trained with 3DGS-MCMC (gated).
- **[GaussianWorld/arkitscenes_mcmc_3dgs](https://huggingface.co/datasets/GaussianWorld/arkitscenes_mcmc_3dgs)** - ARKitScenes trained as Gaussian splats with 3DGS-MCMC (gated).
- **[ShapeSplats/ModelNet_Splats](https://huggingface.co/datasets/ShapeSplats/ModelNet_Splats)** - ModelNet objects as Gaussian splats for 3D learning (gated, non-commercial).
- **[ShapeSplats/Objaverse_Splats](https://huggingface.co/datasets/ShapeSplats/Objaverse_Splats)** - Objaverse objects fitted as Gaussian splats (gated).
- **[Voxel51/gaussian_splatting](https://huggingface.co/datasets/Voxel51/gaussian_splatting)** - Small FiftyOne dataset of Gaussian splats from the original 3DGS paper.
- **[dylanebert/3dgs](https://huggingface.co/datasets/dylanebert/3dgs)** - Collection of ready-to-view Gaussian splat scenes for demos and testing.
- **[yu781986168/3DGS_Mesh_Envs](https://huggingface.co/datasets/yu781986168/3DGS_Mesh_Envs)** - 3DGS-mesh digital-twin environments for the HUGE-Bench UAV vision-language-action benchmark.
- **[anon211/embodied_gaussians](https://huggingface.co/datasets/anon211/embodied_gaussians)** - Data for Physically Embodied Gaussian Splatting, a real-time correctable world model for robotics.
- **[dyn2024/3DGS-QA](https://huggingface.co/datasets/dyn2024/3DGS-QA)** - Subjective quality assessment dataset for 3D Gaussian splatting.

### Papers and Learning

- **[3D Gaussian Splatting for Real-Time Radiance Field Rendering (HF paper page)](https://huggingface.co/papers/2308.04079)** - Hugging Face page for the original paper, with linked models, datasets and Spaces.
- **[SuGaR (HF paper page)](https://huggingface.co/papers/2311.12775)** - Surface-aligned Gaussian splatting for mesh reconstruction and rendering.
- **[Gaussian Splatting SLAM (HF paper page)](https://huggingface.co/papers/2312.06741)** - First monocular SLAM system with Gaussians as the map.
- **[2D Gaussian Splatting (HF paper page)](https://huggingface.co/papers/2403.17888)** - 2DGS for geometrically accurate radiance fields.
- **[Mip-Splatting (HF paper page)](https://huggingface.co/papers/2311.16493)** - Alias-free 3D Gaussian splatting.
- **[AerialMegaDepth (HF paper page)](https://huggingface.co/papers/2504.13157)** - Aerial-ground reconstruction and view synthesis, relevant to drone capture.
- **[4D Gaussian Splatting with Native 4D Primitives (HF paper page)](https://huggingface.co/papers/2412.20720)** - Modeling dynamic scenes with native 4D primitives.
- **[Introduction to 3D Gaussian Splatting](https://huggingface.co/blog/gaussian-splatting)** - Hugging Face blog post explaining how Gaussian splatting works.
- **[Hugging Face 3D ML Course](https://huggingface.co/learn/ml-for-3d-course)** - Free course on machine learning for 3D, including a unit on Gaussian splatting.

## Datasets and Benchmarks

Standard scenes, large captures and benchmarks for training and comparing splatting methods.

- **[Mip-NeRF 360 dataset](https://jonbarron.info/mipnerf360/)** - The unbounded 360 indoor and outdoor scenes used in nearly every 3DGS paper.
- **[Tanks and Temples](https://www.tanksandtemples.org/)** - Benchmark of large real-world scenes with laser-scanned ground truth.
- **[ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/)** - High-fidelity indoor scenes with DSLR images and laser scans.
- **[DL3DV-10K](https://github.com/DL3DV-10K/Dataset)** - Large-scale dataset of 10,000 real-world scene videos for 3D vision.
- **[WayveScenes101](https://github.com/wayveai/wayve_scenes)** - Driving dataset of 101 scenes with varied weather and lighting for novel view synthesis.
- **[NeRF and 3DGS SLAM in the Wild Benchmark](https://github.com/iis-esslingen/nerf-3dgs-benchmark)** - Benchmark for NeRF and Gaussian splatting SLAM under real-world conditions.
- **[InteriorGS](https://github.com/manycore-research/InteriorGS)** - 3D Gaussian splatting dataset of semantically labeled indoor scenes.
- **[3DRealCar Toolkit](https://github.com/xiaobiaodu/3DRealCar_Toolkit)** - Toolkit for the in-the-wild RGB-D car dataset with high-quality captures.
- **[MVImgNet](https://github.com/GAP-LAB-CUHK-SZ/MVImgNet)** - Large-scale dataset of multi-view images of everyday objects.
- **[Waymo Open Dataset](https://github.com/waymo-research/waymo-open-dataset)** - Large driving dataset used for street Gaussian reconstruction research.
- **[nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit)** - Development kit for the nuScenes autonomous driving dataset.
- **[Replica Dataset](https://github.com/facebookresearch/Replica-Dataset)** - Photo-realistic indoor scene reconstructions commonly used for SLAM benchmarks.
- **[ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes)** - Large indoor RGB-D dataset captured with iPad scanners.

## Surveys, Awesome Lists and Tutorials

Where to read next: surveys, other curated lists, notes and learning material.

- **[A Survey on 3D Gaussian Splatting](https://arxiv.org/abs/2401.03890)** - Survey of the field's representations, optimization and applications.
- **[Recent Advances in 3D Gaussian Splatting](https://arxiv.org/abs/2403.11134)** - Survey covering rendering, editing, compression and dynamic scenes.
- **[3D Gaussian as a New Era: A Survey](https://arxiv.org/abs/2402.07181)** - Broad survey of 3D Gaussian splatting methods and applications.
- **[awesome-3D-gaussian-splatting (MrNeRF)](https://github.com/MrNeRF/awesome-3D-gaussian-splatting)** - The largest curated list of 3DGS papers, with code links and project pages.
- **[3D-Gaussian-Splatting-Papers](https://github.com/Awesome3DGS/3D-Gaussian-Splatting-Papers)** - Continuously updated list of 3D Gaussian papers (in Chinese).
- **[awesome-gaussians](https://github.com/longxiang-ai/awesome-gaussians)** - Tracks the latest advances in 3D Gaussian splatting.
- **[Awesome-3DGS (guikunchen)](https://github.com/guikunchen/Awesome3DGS)** - Paper list for Gaussian splatting.
- **[awesome-3DGS (qqqqqqy0227)](https://github.com/qqqqqqy0227/awesome-3DGS)** - Survey, technologies, challenges and opportunities in 3D Gaussian splatting.
- **[awesome-3dgs (pdaicode)](https://github.com/pdaicode/awesome-3dgs)** - List of recent literature on 3D Gaussians.
- **[awesome-gaussian-splatting (tomiwaAdey)](https://github.com/tomiwaAdey/awesome-gaussian-splatting)** - Early curated list of Gaussian splatting resources and papers.
- **[2024 Arxiv Paper List: Gaussian Splatting](https://github.com/Lee-JaeWon/2024-Arxiv-Paper-List-Gaussian-Splatting)** - Paper list of 2024 arXiv Gaussian splatting works.
- **[Awesome-Gaussian-Skills](https://github.com/jaccen/Awesome-Gaussian-Skills)** - Large arXiv-verified catalog of 3DGS methods with agent skills and an MCP server.
- **[awesome-3dgs-for-low-level-vision](https://github.com/moriyaya/awesome-3dgs-for-low-level-vision)** - Papers on 3DGS for low-level vision tasks.
- **[awesome-playcanvas](https://github.com/playcanvas/awesome-playcanvas)** - Curated list of PlayCanvas assets, resources and tools, including splats.
- **[gaussian_splatting_notes](https://github.com/kwea123/gaussian_splatting_notes)** - Detailed explanation of the Gaussian splatting formulae.
- **[3DGS_NOTES](https://github.com/guikunchen/3DGS_NOTES)** - Code notes in Chinese for understanding 3D Gaussian splatting.
- **[splaty](https://github.com/sascha-kirch/splaty)** - Educational 3DGS renderer in pure Python and PyTorch.
- **[3dgs-weekend](https://github.com/benjamin-feldman/3dgs-weekend)** - 3D Gaussian splatting in a weekend tutorial.
- **[2D-Gaussian-Splatting (OutofAi)](https://github.com/OutofAi/2D-Gaussian-Splatting)** - Small 2D Gaussian splatting project for learning the basics.
- **[gsplat docs](https://docs.gsplat.studio)** - Documentation, tutorials and API reference for gsplat.
- **[nerfstudio docs](https://docs.nerf.studio)** - Guides for training splats with Splatfacto and processing your own data.
- **[PlayCanvas Gaussian Splatting guide](https://developer.playcanvas.com/user-manual/gaussian-splatting/)** - User manual covering splat formats, editing and publishing.

## Apps and Hosted Services

Closed-source or hosted tools worth knowing about, listed for completeness. Free tiers and licenses change.

- **[Postshot](https://www.jawset.com/)** - Desktop application for training and editing Gaussian splats and radiance fields (closed source).
- **[Scaniverse](https://scaniverse.com/)** - Free mobile app for capturing and processing splats on device (closed source).
- **[Polycam](https://poly.cam/)** - Capture app and web platform supporting Gaussian splat reconstruction (closed source).
- **[Luma AI](https://lumalabs.ai/)** - Hosted capture and generation service built around Gaussian splats (closed source).
- **[KIRI Engine](https://www.kiriengine.app/)** - Photogrammetry and 3DGS capture app with Blender add-on (closed source app).
- **[Marble](https://marble.worldlabs.ai/)** - World Labs' generative world model that outputs explorable 3D worlds (hosted).

## Related Alpen Lists

Sister lists maintained by Alpen Robotics.

- **[Awesome Alpine Robotics](https://github.com/Alpen-Robotics/awesome-alpine-robotics)** - Alpen sister list: robotics in mountain and natural environments, from legged robots and drones to avalanche rescue, glacier monitoring and wildlife-friendly robotics.
- **[Awesome Natural Terrain Traversability](https://github.com/Alpen-Robotics/awesome-natural-terrain-traversability)** - Alpen sister list: papers, datasets, benchmarks and tools for traversability in natural, off-road and alpine terrain.
- **[Awesome Unitree AS2](https://github.com/Alpen-Robotics/awesome-unitree-as2)** - Alpen sister list: docs, SDKs, simulation, locomotion and field notes for the Unitree AS2 quadruped.

---

## Contributing

Contributions are welcome. Please read the [contribution guidelines](CONTRIBUTING.md) first.  
All suggestions must follow the [awesome manifesto](https://github.com/sindresorhus/awesome/blob/main/awesome.md).

---

## License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)  
Released under Creative Commons Zero.
