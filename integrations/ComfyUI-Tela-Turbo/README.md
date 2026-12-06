# ComfyUI-Tela-Turbo

将 ComfyUI 中 MiniMax-H3 的推理与加速引擎无缝切换至 **Tela**（Blackwell `sm_120` NVFP4 + FP4 注意力 + Spark），同时完整保留 ComfyUI 下游超分（SeedVR2 / FlashVSR）、插帧（RIFE）、拼接与保存节点。

## 核心特性

- **零手动运维**：首次执行自动拉起本机 `tela serve`（默认 `127.0.0.1:8765`），保持权重与 Qwen3-VL 缓存热驻留。
- **16 GB 显存自动接力**：
  - 推理前自动卸载 ComfyUI 已占显存（`unload_all_models`）。
  - 推理后默认调用 `POST /free` 立即归还显存，下游 SeedVR2 / FlashVSR / RIFE 直接满血运行、不爆显存。
- **任意画风/角色 LoRA 热插拔（3 槽 `TelaLoRAStack`，支持无限级联）**：
  - 选 `auto` 时，NVFP4/INT4 底模自动走 `:branch` 运行时旁路（切换 LoRA 仅 ~100ms，不重载 12.83 GB 底模）；INT8/BF16 底模自动走 `:fold`。
  - 配合内置 Pika 6 步的 NVFP4 底模使用时，无需再挂载加速 LoRA，直接叠加任意画风/角色 LoRA。
- **完整 H3 能力**：
  - Ref2VA 多参考图 + 动作/舞蹈参考视频 + 参考音轨
  - FL2VA 文生 / 首尾帧
  - `--canvas` + `--denoise` 低噪二采精修
  - 原生 `--window-frames` + ` || ` 多段分镜长视频
  - 原生 `--pins` 多关键帧钉帧
  - 64×64 极速纯语音生成（直接输出 ComfyUI `AUDIO`）

## 安装方式

将 `integrations/ComfyUI-Tela-Turbo` 复制或软链接到 `ComfyUI/custom_nodes/ComfyUI-Tela-Turbo` 即可。

`tela` 可执行文件查找顺序：
1. 环境变量 `TELA_BIN`
2. 节点目录下的 `tela_local.json`（格式：`{"tela_bin": "/path/to/tela"}`）
3. 相对路径 `../../build/tela(.exe)`（软链接自本仓库时自动生效）
4. 系统 `PATH` 中的 `tela`

模型目录默认自动复用 ComfyUI 的 `models/` 目录（可通过 `TELA_MODELS` 覆盖）。

## 节点清单（分类：`Tela 极速版`）

- `TelaH3Generate`（Tela H3 极速推理引擎）
- `TelaImageGenerate`（Tela H3 极速出图/编辑）
- `TelaLoRAStack`（Tela LoRA 堆叠器，内置 3 槽，可无限串联）
- `TelaRefStack`（Tela 参考素材堆叠器，内置 4 槽，可无限串联）
- `TelaFreeVRAM`（Tela 释放显存）
