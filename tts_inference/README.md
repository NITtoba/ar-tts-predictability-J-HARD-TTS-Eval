# Kanade: greedy inference

J-HARD の `repetition`・`continuation` 各50文を、**greedy・各文1回・バッチサイズ1** で評価する。生成器は bf16、最大新規生成長4096、repetition penalty 1.05に固定。

## 構成

- `infer.py` — 音声とtraceを生成する。既存の出力がある場合は上書きせず停止する。
- `token_trace.py` — トークン確率の計測。

- `reference/260-123286-0028.orig.wav` — LibriSpeech `test-clean` の単一の英語話者発話（発話ID：260-123286-0028）。全条件で共通の global embedding を抽出するために使用する。ライセンスは CC BY 4.0。出典と帰属表示は [reference/LICENSE](reference/LICENSE) を参照する。

## 一括評価

このリポジトリを再現リポジトリの直下にサブモジュールとして配置する。再現リポジトリの `output_dirs/` に学習済みモデル、`token_transforms/frozen_tables/` に変換表を用意する。参照音声はこのリポジトリの `tts_inference/reference/260-123286-0028.orig.wav` を使用する。

推論用の Python 環境を有効にし、このリポジトリのルートから実行する。

```sh
CUDA_VISIBLE_DEVICES=0 bash tts_inference/run_eval_d0-d2.sh
CUDA_VISIBLE_DEVICES=1 bash tts_inference/run_eval_i1-i3-s.sh
```

ASR・CER 評価用の Python 環境を有効にし、音声生成後に実行する。既存の評価結果は上書きされる。

```sh
CUDA_VISIBLE_DEVICES=0 bash tts_inference/run_asr-cer_d0-d2.sh
CUDA_VISIBLE_DEVICES=1 bash tts_inference/run_asr-cer_i1-i3-s.sh
```

## 推論

参照音声はスクリプトのあるディレクトリ内の `reference/260-123286-0028.orig.wav` を既定で読み込む。

```sh
python tts_inference/infer.py \
  --tts-model-dir /path/to/checkpoint \
  --condition d0 \
  --out-root /path/to/tts_data/pre-trained_d0_0 \
  --seed 0
```

7条件×3 seedをそれぞれ実行する。既存の出力がある場合は上書きせず停止する。

### 停止条件と音声の復号

EOSが出力されるか、生成上限に達するまで生成を続ける。音声終了トークン（`end_semantic`）が出力されても生成は止めない。

| `end_semantic` | EOS | 音声ファイル | 記録される終了理由 |
|---|---|---|---|
| あり | あり | 音声トークンを復号 | `eos` |
| あり | なし | 音声トークンを復号 | `max_new_tokens_or_context_limit` |
| なし | あり | 1秒の無音 | `eos` |
| なし | なし | 1秒の無音 | `max_new_tokens_or_context_limit` |

`start_semantic` と `end_semantic` の間の音声トークンを復号する。`end_semantic` が出力されなかった場合も、有効な音声トークンは系列長の集計とtraceに用いる。音声の生成や復号に失敗した場合は、1秒の無音を出力する。系列情報が不正な場合は集計時にエラーとする。

音声とtraceの出力先は次のとおり（`{out-root}` は `--out-root` の指定値）。

- `{out-root}/{subset}/{stem}-0.wav`
- `{out-root}_trace/{subset}/{stem}-0.json`
- `{out-root}_trace/inference_trace.jsonl`

`token_trace.finish_reason` には生成の終了理由を、`audio_status` には音声の復号結果（成功：`ok`、無音出力：`silence_fallback`）を記録する。`end_semantic` の有無は生成トークン列から判定する。

## データの取得

```bash
# データセットをダウンロードする。
hf download \
    2121-8/ar-tts-predictability-evaluation-data \
    wav.tar.gz trace.tar.gz \
    --repo-type dataset \
    --revision 1371c535ef21c56ec1599dc032438c4c2496757d \
    --local-dir evaluation-data

# データセットを展開する。
mkdir -p tts_inference/tts_data
tar -xzf evaluation-data/wav.tar.gz -C tts_inference/tts_data
tar -xzf evaluation-data/trace.tar.gz -C tts_inference/tts_data
```