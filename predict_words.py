"""Suggest the next Japanese word using a local pretrained language model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from translate import UNKNOWN

MODEL_ID = 'rinna/japanese-gpt2-xsmall'
INSTALL_COMMAND = 'python -m pip install "transformers>=4.50,<5" sentencepiece janome'
MAX_SUGGESTIONS = 5
SEED_COUNT = 20


def prediction_prefix(text):
    if UNKNOWN in text:
        return ''
    return ''.join(text.split())


def _next_words(continuations, tokenize):
    words = []
    for continuation in continuations:
        continuation = continuation.strip()
        if not continuation or continuation[0] in '。！？!?、,.' or '\ufffd' in continuation:
            continue
        first = next(iter(tokenize(continuation)), '')
        # Japanese model tokens can be isolated kana fragments of a word.
        if len(first) == 1 and '\u3040' <= first <= '\u30ff':
            continue
        if any(char.isalnum() for char in first) and first not in words:
            words.append(first)
            if len(words) == MAX_SUGGESTIONS:
                break
    return tuple(words)


class WordPredictor:
    def __init__(self):
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from janome.tokenizer import Tokenizer
            from sentencepiece import SentencePieceProcessor
            from transformers import AutoModelForCausalLM
        except ImportError as error:
            raise RuntimeError(f'PyTorch and the prediction packages are required. Run {INSTALL_COMMAND}') from error

        self.torch = torch
        self.words = Tokenizer(wakati=True)
        try:
            local = Path(MODEL_ID)
            vocab = local / 'spiece.model' if local.is_dir() else Path(hf_hub_download(MODEL_ID, 'spiece.model'))
            # Loading the bytes avoids native file-name encoding issues on Windows.
            self.tokenizer = SentencePieceProcessor(model_proto=vocab.read_bytes())
            self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, use_safetensors=True).eval()
        except (OSError, ImportError, ValueError, RuntimeError) as error:
            raise RuntimeError(f'Could not load {MODEL_ID}: {error}') from error
        self.pad_token = self.tokenizer.piece_to_id('[PAD]')
        self.special_tokens = {self.tokenizer.piece_to_id(piece) for piece in (
            '<s>', '</s>', '<unk>', '[PAD]', '[SEP]', '[CLS]', '[MASK]',
        )}

    def predict(self, text):
        prefix = prediction_prefix(text)
        if not prefix:
            return ()
        tokens = self.tokenizer.encode(prefix.lower(), out_type=int)[-128:]
        if not tokens:
            return ()
        input_ids = self.torch.tensor([tokens], dtype=self.torch.long)

        with self.torch.inference_mode():
            logits = self.model(input_ids=input_ids).logits[0, -1]
            ranked = logits.topk(min(logits.numel(), SEED_COUNT + len(self.special_tokens))).indices.tolist()
            seeds = [token for token in ranked if token not in self.special_tokens][:SEED_COUNT]
            if not seeds:
                return ()
            # Use distinct first tokens so the generated options can start with different words.
            branches = self.torch.cat((input_ids.expand(len(seeds), -1),
                                       input_ids.new_tensor(seeds).unsqueeze(1)), dim=1)
            output = self.model.generate(
                input_ids=branches, attention_mask=self.torch.ones_like(branches),
                do_sample=False, max_new_tokens=6, pad_token_id=self.pad_token,
            )
        continuations = (
            self.tokenizer.decode([token for token in generated if token not in self.special_tokens])
            for generated in output[:, len(tokens):].tolist()
        )
        return _next_words(continuations, self.words.tokenize)


class LiveWordSuggestions:
    """Keep at most one prediction running without blocking the camera loop."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.pending_prefix = ''
        self.last_reported = ''

    def poll(self, text):
        prefix = prediction_prefix(text)
        result = None
        if self.pending is not None and self.pending.done():
            pending, self.pending = self.pending, None
            words = pending.result()
            if prefix == self.pending_prefix:
                self.last_reported = prefix
                result = words
        if prefix and self.pending is None and prefix != self.last_reported:
            self.pending_prefix = prefix
            self.pending = self.executor.submit(self.predictor.predict, prefix)
        return result

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


def format_suggestions(words):
    return '続きの候補: ' + (' ／ '.join(words) if words else '候補なし')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', help='Text that has already been entered.')
    args = parser.parse_args()
    if not prediction_prefix(args.text):
        parser.error('Enter text without an uncertain braille cell (□).')
    try:
        predictor = WordPredictor()
        predictor.torch.set_num_threads(min(4, predictor.torch.get_num_threads()))
        print(format_suggestions(predictor.predict(args.text)))
    except RuntimeError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
