# モデルの準備

[English](README.md) | 日本語

ffs_ros2 で使う TensorRT エンジンを、NVIDIA が公開している ONNX から作る手順です。
このディレクトリは colcon のビルド対象外です（`COLCON_IGNORE`）。ダウンロードした ONNX（`onnx/`）と生成したエンジン（`engines/`）は git の管理対象外です。

## 使用するモデル

| 項目 | 内容 |
|---|---|
| モデル | C-Fast-FoundationStereo（[nvidia/c-fast-foundationstereo](https://huggingface.co/nvidia/c-fast-foundationstereo)） |
| ライセンス | [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/)（商用利用可） |
| ONNX | `c_fast_foundationstereo_bp2_dynbatch_480x736.onnx`（入力 480×736 固定、既定）<br>`c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx`（入力解像度を変更可能） |

`download.sh` は再現性のため、Hugging Face のリビジョンを固定して取得します。

## 手順

```bash
cd <ffs_ros2 のディレクトリ>/models

# 1. ONNX をダウンロード（ライセンスへの同意を求められます）
./download.sh                      # 480x736 版
./download.sh --dynhw              # 解像度可変版も取得する場合

# 2. TensorRT エンジンに変換（FP16。RTX 3060 Laptop で約 25 分かかります）
./build_engine.sh onnx/c_fast_foundationstereo_bp2_dynbatch_480x736.onnx
#   -> engines/c_fast_foundationstereo_bp2_dynbatch_480x736_fp16.engine

# 解像度可変版は解像度（32 の倍数）を指定
./build_engine.sh onnx/c_fast_foundationstereo_bp2_dynbatch_dynhw.onnx --height 480 --width 864

# 3. 生成したエンジンを指定して起動
ros2 launch ffs_ros2 ffs.launch.py \
  engine_path:=<ffs_ros2 のディレクトリ>/models/engines/c_fast_foundationstereo_bp2_dynbatch_480x736_fp16.engine
```

- エンジンは GPU と TensorRT のバージョンに依存します。実行する PC 上で作成し、GPU や TensorRT を変えたら作り直してください。
- 変換にはシステムの `trtexec`（apt の `libnvinfer-bin`）を使います。ノードと同じ TensorRT でエンジンが作られます。
- 入力画像はアスペクト比を保ったままエンジンの解像度に縮小して推論されます。D405 / D435i の 848×480 も、Gemini 305 の 1280×800 も、480×736 版でそのまま使えます。
