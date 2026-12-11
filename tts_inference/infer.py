#!/usr/bin/env python3
"""Generate J-HARD audio and traces: one greedy generation per text, EOS-only stop."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_TABLE_ROOT = PROJECT_ROOT / "token_transforms/frozen_tables"
DEFAULT_REFERENCE = SCRIPT_DIR / "reference/260-123286-0028.orig.wav"
CODEC_MODEL = "frothywater/kanade-25hz"
CODEC_REVISION = "16c9a61ff94a1a197306ab0d4c71865a2ffafbd1"
CONDITIONS = ("d0", "d1", "d2", "static", "i1", "i2", "i3")
SUBSETS = ("repetition", "continuation")
MAX_NEW_TOKENS = 4096
REPETITION_PENALTY = 1.05
SILENCE_SECONDS = 1.0


class SemanticVocabulary:
    """Extract semantic tokens; report whether end_semantic closed the audio section."""

    def __init__(self, tokenizer):
        vocab = tokenizer.get_vocab()
        self.start_id = vocab["<|start_semantic_token|>"]
        self.end_id = vocab["<|end_semantic_token|>"]
        self.eos_id = tokenizer.eos_token_id
        self.content = {vocab[f"<|semantic_{i}|>"]: i for i in range(12800)}
        if (self.eos_id is None or len(self.content) != 12800
                or len({self.start_id, self.end_id, self.eos_id}) != 3
                or self.start_id in self.content or self.end_id in self.content or self.eos_id in self.content):
            raise ValueError("invalid tokenizer special/audio token IDs")

    def parse(self, generated_ids):
        ids = list(generated_ids)
        if not ids or ids[0] != self.start_id:
            raise ValueError("missing start_semantic audio boundary")
        complete = self.end_id in ids[1:]
        end = ids.index(self.end_id, 1) if complete else len(ids) - (ids[-1] == self.eos_id)
        if end == 1:
            raise ValueError("empty audio token section")
        try:
            semantic = [self.content[token] for token in ids[1:end]]
        except KeyError as exc:
            raise ValueError(f"unexpected token in audio section: {exc.args[0]}") from exc
        return semantic, list(range(1, end)), complete


def build_inline_reading_text(text, analyzer):
    parts, cursor = [], 0
    for span in analyzer.analyze(text).spans:
        if not span.surface or not span.reading:
            continue
        start = text.find(span.surface, cursor)
        if start < 0:
            raise ValueError(f"failed to align ruby span: {span.surface}")
        end = start + len(span.surface)
        parts.extend((text[cursor:start], f"{span.reading}[{span.surface}]"))
        cursor = end
    return "".join([*parts, text[cursor:]])


def iter_benchmark_items(corpora_dir):
    seen = set()
    for subset in SUBSETS:
        path = Path(corpora_dir) / f"{subset}.txt"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split("|", 3)
            if len(fields) != 4 or not fields[3].strip():
                raise ValueError(f"{path}:{number}: expected four fields with target text")
            stem = Path(fields[2]).stem
            if not stem or (subset, stem) in seen:
                raise ValueError(f"{path}:{number}: duplicated or empty stem: {stem}")
            seen.add((subset, stem))
            yield subset, stem, fields[3]


def load_inverse(condition, table_root):
    if condition == "d0":
        return None
    sys.path.insert(0, str(PROJECT_ROOT))
    from token_transforms.tables import DoseTransform
    return DoseTransform(condition, table_root)


def generate_one(text, tokenizer, model, analyzer, vocabulary):
    """Generate until EOS or the token limit, then locate the completed audio section."""
    import torch
    from transformers import GenerationConfig
    from token_trace import GreedyTraceProcessor, finish_trace

    result = {
        "rendered_text": None, "generated_text": None, "token_trace": None,
        "semantic_ids_model": None, "semantic_positions": None, "error": None,
    }
    try:
        rendered = build_inline_reading_text(text, analyzer)
        result["rendered_text"] = rendered
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": rendered}], tokenize=False, add_generation_prompt=True
        )
        tokenized = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
        prompt_width = tokenized["input_ids"].shape[1]
        context = int(model.config.max_position_embeddings)
        if prompt_width >= context:
            raise ValueError("prompt exhausts the model context window")
        limit = min(MAX_NEW_TOKENS, context - prompt_width)
        config = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True,
            max_new_tokens=limit, repetition_penalty=1.0,
            bos_token_id=tokenizer.bos_token_id, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=vocabulary.eos_id, return_dict_in_generate=True,
        )
        tracer = GreedyTraceProcessor(vocabulary.eos_id, vocabulary.end_id, REPETITION_PENALTY)
        with torch.inference_mode():
            output = model.generate(**tokenized, generation_config=config, logits_processor=[tracer])
        generated = output.sequences[0, prompt_width:].detach().cpu().tolist()
        trace = finish_trace(tracer.to_cpu(), generated)
        trace.update(prompt_token_count=prompt_width, effective_max_new_tokens=limit)
        result["token_trace"] = trace
        result["generated_text"] = tokenizer.decode(generated, skip_special_tokens=False)
        # Audio is complete when end_semantic is present, even if EOS was not generated.
        ids, positions, complete = vocabulary.parse(generated)
        result.update(semantic_ids_model=ids, semantic_positions=positions)
        if not complete:
            result["error"] = ValueError("audio section has no end_semantic")
    except Exception as exc:
        result["error"] = exc
    return result


class KanadeRuntime:
    def __init__(self, reference_audio, device):
        from kanade_tokenizer import KanadeModel, load_audio, load_vocoder

        self.device = device
        self.codec = KanadeModel.from_pretrained(CODEC_MODEL, revision=CODEC_REVISION).eval().to(device)
        if self.codec.local_quantizer.fsq.levels != [8, 8, 8, 5, 5]:
            raise ValueError("codec FSQ levels do not match trained tables")
        self.sample_rate = self.codec.config.sample_rate
        self.vocoder = load_vocoder(self.codec.config.vocoder_name).eval().to(device)
        reference = load_audio(str(reference_audio), sample_rate=self.sample_rate).to(device)
        self.reference_embedding = self.codec.encode(reference, return_content=False).global_embedding

    def synthesize(self, ids):
        import torch
        from kanade_tokenizer import vocode

        with torch.inference_mode():
            mel = self.codec.decode(
                content_token_indices=torch.tensor(ids, dtype=torch.long, device=self.device),
                global_embedding=self.reference_embedding,
            )
            return vocode(self.vocoder, mel.unsqueeze(0))[0].detach().float().cpu().numpy()


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_audio(path, runtime, codec_ids, error):
    try:
        if error is not None:
            raise error
        samples = np.asarray(runtime.synthesize(codec_ids), dtype=np.float32)
        if samples.ndim != 1 or not samples.size or not np.all(np.isfinite(samples)):
            raise ValueError("decoder produced invalid audio")
    except Exception as exc:
        error = exc
        samples = np.zeros(max(1, round(runtime.sample_rate * SILENCE_SECONDS)), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.wav")
    sf.write(temp, samples, runtime.sample_rate, subtype="PCM_16")
    temp.replace(path)
    return {
        "audio_status": "ok" if error is None else "silence_fallback",
        "error_type": None if error is None else type(error).__name__,
        "error": None if error is None else str(error),
        "sample_rate": int(runtime.sample_rate),
        "audio_samples": int(len(samples)),
        "audio_duration_seconds": len(samples) / runtime.sample_rate,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_signature(args, inverse, device):
    model_files = sorted(p for p in args.tts_model_dir.iterdir()
                         if p.suffix in (".json", ".safetensors", ".bin", ".jinja", ".model"))
    if not any(p.suffix in (".safetensors", ".bin") for p in model_files):
        raise FileNotFoundError(f"no model weights in {args.tts_model_dir}")
    return {
        "condition": args.condition, "seed": args.seed,
        "tts_model_dir": str(args.tts_model_dir.resolve()),
        "model_files_sha256": {p.name: sha256(p) for p in model_files},
        "reference_sha256": sha256(args.reference_audio),
        "table_sha256": None if inverse is None else sha256(inverse.table_file),
        "codec_model": CODEC_MODEL, "codec_revision": CODEC_REVISION,
        "greedy": True, "dtype": "bfloat16", "device": str(device),
        "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": REPETITION_PENALTY,
        "subsets": list(SUBSETS),
        "corpora_sha256": {subset: sha256(args.corpora_dir / f"{subset}.txt") for subset in SUBSETS},
        "inference_code_sha256": sha256(Path(__file__)),
        "trace_code_sha256": sha256(SCRIPT_DIR / "token_trace.py"),
    }


def semantic_trace(result, codec_ids, reset_period):
    trace = result["token_trace"]
    fields = (
        "selected_logprobs_model", "selected_logprobs_policy",
        "surprisal_model_nats", "surprisal_policy_nats",
        "p_eos_model", "p_eos_policy", "p_end_semantic_model", "p_end_semantic_policy",
    )
    return [
        {
            "semantic_index": index, "generation_step": step,
            "model_semantic_id": result["semantic_ids_model"][index],
            "codec_semantic_id": codec_ids[index],
            "semantic_time_seconds": index / 25,
            "position_mod_reset": None if reset_period is None else index % reset_period,
            "is_transform_reset_boundary": bool(reset_period and index % reset_period == 0),
            **{field: trace[field][step] for field in fields},
        }
        for index, step in enumerate(result["semantic_positions"])
    ]


def compact_record(payload):
    """Fields consumed by Table 4–6 analysis; full per-utterance trace stays as JSON."""
    return {
        key: payload[key]
        for key in (
            "sample_id", "condition", "subset", "stem", "text", "audio_status",
            "audio_duration_seconds", "n_semantic_tokens", "token_trace", "semantic_trace",
        )
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tts-model-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--reference-audio", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--table-root", type=Path, default=DEFAULT_TABLE_ROOT)
    parser.add_argument("--corpora-dir", type=Path, default=SCRIPT_DIR.parent / "corpora")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from furigana_spans import AnalyzerConfig, RubyAnalyzer

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    inverse = load_inverse(args.condition, args.table_root)
    signature = run_signature(args, inverse, device)
    trace_root = Path(f"{args.out_root}_trace")
    reset_period = None if inverse is None or args.condition == "static" else inverse.transform.reset_period
    items = list(iter_benchmark_items(args.corpora_dir))
    if len(items) != 100:
        raise ValueError(f"expected 100 benchmark texts; got {len(items)}")
    paths = [
        (args.out_root / subset / f"{stem}-0.wav", trace_root / subset / f"{stem}-0.json")
        for subset, stem, _ in items
    ]
    existing = [str(p) for pair in paths for p in pair if p.exists()]
    if (trace_root / "inference_trace.jsonl").exists() or existing:
        raise FileExistsError(f"refusing to overwrite an existing run: {existing[:3]}")

    tokenizer = AutoTokenizer.from_pretrained(args.tts_model_dir, use_fast=True)
    vocabulary = SemanticVocabulary(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.tts_model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(device)
    analyzer = RubyAnalyzer(AnalyzerConfig(dictionary="core", split_mode="C", reading_script="hiragana"))
    runtime = KanadeRuntime(args.reference_audio, device)
    errors, output_records = 0, []
    for (subset, stem, text), (wav, sidecar) in zip(items, paths):
        result = generate_one(text, tokenizer, model, analyzer, vocabulary)
        codec_ids, rows, error = None, [], result["error"]
        if result["semantic_ids_model"] is not None:
            try:
                ids = result["semantic_ids_model"]
                codec_ids = ids if inverse is None else inverse.inverse_tokens(ids)
                rows = semantic_trace(result, codec_ids, reset_period)
            except Exception as exc:
                error = exc
        audio_status = write_audio(wav, runtime, codec_ids, error)
        payload = {
            "sample_id": f"{subset}/{stem}-0", "subset": subset, "stem": stem,
            "condition": args.condition, "text": text, "out_wav": str(wav),
            "rendered_text": result["rendered_text"],
            "generated_text": result["generated_text"],
            "semantic_ids_model": result["semantic_ids_model"],
            "semantic_ids_codec": codec_ids,
            "n_semantic_tokens": (None if result["semantic_ids_model"] is None
                                  else len(result["semantic_ids_model"])),
            "token_trace": result["token_trace"], "semantic_trace": rows,
            "inverse": {
                "condition": args.condition,
                "reset_period": reset_period,
                "table": None if inverse is None else str(inverse.table_file)
            },
            **audio_status,
        }
        write_json_atomic(sidecar, payload)
        output_records.append(compact_record(payload))
        errors += payload["audio_status"] != "ok"
        print(f"{payload['audio_status']} {payload['sample_id']} {result['token_trace']['finish_reason'] if result['token_trace'] else 'no_trace'}", flush=True)

    trace_root.mkdir(parents=True, exist_ok=True)
    aggregate = trace_root / "inference_trace.jsonl"
    temp = aggregate.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for record in output_records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(aggregate)
    write_json_atomic(trace_root / "run_summary.json", {"items": len(items), "errors": errors, "run_signature": signature})
    print(f"wrote {len(items)} records; errors={errors}")


if __name__ == "__main__":
    main()