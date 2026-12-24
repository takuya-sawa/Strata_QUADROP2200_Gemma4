# RTX 3070 (8 GB) で Muse Glimmer 1.5 を動かす

Quadro P2200 (sm_61) 用にビルドした `strata-glimmer` は **3070 (sm_86) では動きません**
(CUDA は前方互換がない)。3070 では sm_86 向けにビルドし直してください。

## 1. 3070 マシンの準備

- CUDA Toolchain (nvcc) が必要。GCC は nvcc のバージョン上限に注意
  (CUDA 12.2 なら gcc-12 以下)。
- ディスク空き 15 GB 程度。

```bash
# リポジトリを取得
git clone https://github.com/takuya-sawa/Strata_QUADROP2200_Gemma4.git
cd Strata_QUADROP2200_Gemma4

# sm_86 向けにビルド (Glimmer だけ。数珠玉に時間がかかります)
cmake -S . -B build-3070 \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DSTRATA_BUILD_GLIMMER=ON \
  -DSTRATA_BUILD_TESTS=OFF
cmake --build build-3070 --target strata-glimmer -j$(nproc)
```

注: `STRATA_EXPERIMENTAL_SM60` は P2200 用のフラグなので **付けない**こと。
3070 はネイティブの sm_86 パス (`glimmer_ampere_sm86.cuh`、DP4A なしの通常パス) を使います。

## 2. モデルファイル (~/models/ に置く)

P2200 のマシンからコピーするか、HuggingFace から取り直します:

| ファイル | 大きさ | 備考 |
| --- | --- | --- |
| `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf` | 10.2 GB | 本体 |
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` | 1.75 GB | drafter (指定空間加速、2〜3 倍期待) |

取り直場合:

```bash
pip install -U huggingface_hub
huggingface-cli download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  --local-dir ~/models/
```

## 3. 起動 (JSON stdio、まず動作確認)

```bash
./build-3070/strata-glimmer \
  --model ~/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf \
  --serve-stdio
```

起動日志で確認すること:

- `arch` に `ampere` / `sm86` が出ること (pascal ならビルド設定違い)
- GPU/CPU のレイヤー分割数 (8 GB VRAM なら P2200 の 34/52 CPU より many が GPU 側のはず)
- VRAM 使用量 (`nvidia-smi` でも確認)

動作確認リクエスト (1 行 JSON):

```json
{"ids":[1,2,3],"max_tokens":16}
```

## 4. drafter 付き (速度を上げる)

```bash
./build-3070/strata-glimmer \
  --model ~/models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf \
  --draft ~/models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --serve-stdio
```

drafter は 1.75 GB の VRAM を追加で使います。VRAM が足りなければ
(--draft なしの状態のほうが速い、という場合だけ) 外してください。

## 期待値

| 構成 | 予想 |
| --- | --- |
| Q4_K を llama.cpp で素直に (会社で試した構成) | 6 t/s (VRAM 溢れて CPU 律速) |
| Strata Glimmer + IQ2_XS (hybrid、drafter なし) | 数〜10 t/s |
| Strata Glimmer + IQ2_XS + DFlash-2 drafter | 10〜25 t/s (出力種別による) |

64 GB RAM があるので hybrid 配置は楽です。Q4_K (17 GB) を使いたい場合は
`--model` を Q4_K ファイルに替えれば同じ手順です (RAM に載ります)。

## 速度を報告してほしい項目

1. 起動日志のレイヤー分割 (何レベルが GPU / CPU か)
2. `nvidia-smi` の VRAM 使用量
3. 16 token 生成の wall time (`--serve-stdio` の出力 timing、または時刻差)
4. drafter あり/なしの比較

この結果を P2200 の記録 (docs/UPSTREAM_ENGINE_v0.1.92.ja.md) に追記します。