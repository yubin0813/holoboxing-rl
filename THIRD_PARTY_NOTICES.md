# 第三方声明

本仓库的代码与文档基于或依赖以下第三方项目，未在本仓库中打包以下资产：

1. **HoloMotion**
   - 项目：<https://github.com/HorizonRobotics/HoloMotion>
   - 许可证：Apache License 2.0（见上游仓库 `LICENSE`）
   - 本仓库 `overlay/` 与 `patches/` 中的训练代码改动基于上游 commit `f52dd81` 附近版本生成，使用时请保留上游版权与许可声明。

2. **HoloMotion_models / HoloMotion_motion_tracking_model_v2.0.0**
   - 地址：<https://huggingface.co/HorizonRobotics/HoloMotion_models/tree/main/HoloMotion_motion_tracking_model_v2.0.0>
   - 许可证：CC-BY-NC-SA-4.0
   - 本仓库不包含 `model_10500.onnx`（约 1.6 GB），请从上述 Hugging Face 仓库获取，并遵守非商用与相同方式共享等条款。

3. **HoloMotion_assets（holoboxing 资源包）**
   - 地址：<https://huggingface.co/datasets/HorizonRobotics/HoloMotion_assets>
   - 本仓库不包含资源包与训练数据，请按上游说明下载。

4. **官方评测镜像**
   - `horizonrobotics/holomotion:holoboxing-eval-v12-amd64`
   - 本仓库不包含镜像归档（约 3.65 GB）；`setup-docker.sh` 仅提供本机安装与导入说明。

本仓库自研部分（含 `overlay/`、`patches/` 中基于 HoloMotion 的改动）采用 Apache License 2.0，
许可证全文见 [LICENSE](LICENSE)，上游版权与许可声明见 [NOTICE](NOTICE)。
