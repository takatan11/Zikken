"""Suggest the next Japanese word using a local pretrained language model."""

import argparse
import os
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import NamedTuple

from translate import UNKNOWN, kana_to_braille

MODEL_ID = 'rinna/japanese-gpt2-xsmall'
INSTALL_COMMAND = 'python -m pip install "transformers>=4.50,<5" sentencepiece janome'
MAX_SUGGESTIONS = 5
SEED_COUNT = 20
KANA_READING = re.compile(r'[ぁ-ゖゝゞー0-9、。！？,.!?]+')
HIRAGANA = {code: code - 0x60 for code in range(0x30A1, 0x30F7)}
BRAILLE_PRONUNCIATION = {('は', 'わ'), ('へ', 'え'), ('う', 'ー')}


class WordSuggestion(NamedTuple):
    kana: str
    braille: str


def prediction_prefix(text):
    if UNKNOWN in text:
        return ''
    return ' '.join(text.split())


def _normalize_topic_particle(part, tokenize):
    if not part.endswith('わ'):
        return part
    original = list(tokenize(part))
    if len(original) < 2 or original[-1].surface != 'わ':
        return part
    noun, particle = original[-2:]
    if not (noun.part_of_speech.startswith('名詞,') and noun.reading != '*'
            and particle.part_of_speech.startswith('助詞,')):
        return part

    candidate = part[:-1] + 'は'
    parsed = list(tokenize(candidate))
    if not parsed or parsed[-1].surface != 'は' or not parsed[-1].part_of_speech.startswith('助詞,係助詞,'):
        return part
    # A replacement must preserve the segmentation and parts of speech before the particle.
    before = [(token.surface, token.part_of_speech) for token in original[:-1]]
    after = [(token.surface, token.part_of_speech) for token in parsed[:-1]]
    return candidate if before == after else part


def _model_prefix(text, tokenize):
    return ''.join(_normalize_topic_particle(part, tokenize) for part in prediction_prefix(text).split())


def _written_prefix(reading, converter):
    if converter is None or not KANA_READING.fullmatch(reading) or not any('ぁ' <= char <= 'ゖ' for char in reading):
        return reading
    segments = converter.convert(reading)
    if ''.join(segment.reading for segment in segments) != reading or any(not segment.candidates for segment in segments):
        return reading
    return ''.join(segment.candidates[0] for segment in segments)


def _open_converter():
    try:
        from mozc_ffi import Mozc, MozcError
    except ImportError:
        warnings.warn('Kana-kanji conversion is unavailable. Run python -m pip install mozc-ffi==0.3.0.')
        return None
    try:
        return Mozc(incognito=True)
    except (MozcError, OSError) as error:
        warnings.warn(f'Kana-kanji conversion is unavailable: {error}')
        return None


def _next_tokens(continuations, tokenize):
    seen = set()
    for continuation in continuations:
        continuation = continuation.strip()
        if not continuation or continuation[0] in '。！？!?、,.' or '\ufffd' in continuation:
            continue
        token = next(iter(tokenize(continuation)), None)
        if token is None:
            continue
        first = token.surface
        # Keep valid particles such as は even when they are a single kana.
        if len(first) == 1 and '\u3040' <= first <= '\u30ff' and not token.part_of_speech.startswith('助詞,'):
            continue
        if any(char.isalnum() for char in first) and first not in seen:
            seen.add(first)
            yield token


def _display_suggestions(tokens):
    words = []
    for token in tokens:
        reading = token.surface if token.reading == '*' else token.reading
        kana = reading.translate(HIRAGANA)
        phonetic = token.phonetic.translate(HIRAGANA)
        written = kana
        if len(phonetic) == len(kana):
            written = ''.join(sound if (char, sound) in BRAILLE_PRONUNCIATION else char
                              for char, sound in zip(kana, phonetic))
        braille = kana_to_braille(written)
        if not braille:
            continue
        candidate = WordSuggestion(kana, braille)
        if candidate not in words:
            words.append(candidate)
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
        self.words = Tokenizer()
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
        self.converter = _open_converter()

    def predict(self, text):
        return tuple(token.surface for token in islice(self._predict_tokens(text), MAX_SUGGESTIONS))

    def predict_for_display(self, text):
        return _display_suggestions(self._predict_tokens(text))

    def _predict_tokens(self, text):
        reading = _model_prefix(text, self.words.tokenize)
        prefix = _written_prefix(reading, self.converter)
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
        return _next_tokens(continuations, self.words.tokenize)

    def close(self):
        if self.converter is not None:
            self.converter.close()
            self.converter = None


class LiveWordSuggestions:
    """Keep at most one prediction running without blocking the camera loop."""

    def __init__(self, predictor):
        self.predictor = predictor
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.pending_prefix = ''
        self.last_reported = ''
        self.last_words = None

    def poll(self, text):
        prefix = prediction_prefix(text)
        if self.pending is not None and self.pending.done():
            pending, self.pending = self.pending, None
            words = pending.result()
            if prefix == self.pending_prefix:
                self.last_reported = prefix
                self.last_words = words
        if prefix == self.last_reported:
            return self.last_words
        if prefix and self.pending is None:
            self.pending_prefix = prefix
            self.pending = self.executor.submit(self.predictor.predict_for_display, prefix)
        return None

    def close(self):
        if self.pending is not None:
            self.pending.cancel()
        self.executor.submit(self.predictor.close)
        self.executor.shutdown(wait=False)


def format_suggestions(words, encoding=None):
    if not words:
        return '続きの候補: 候補なし'
    lines = ['続きの候補']
    for word in words:
        braille = word.braille
        if encoding:
            try:
                braille.encode(encoding)
            except UnicodeEncodeError:
                dot_numbers = []
                for cell in braille:
                    mask = ord(cell) - 0x2800
                    dot_numbers.append(''.join(str(dot) for dot in range(1, 7) if mask & (1 << (dot - 1))) or '0')
                braille = ' / '.join(dot_numbers)
        lines.append(f'{word.kana}  {braille}')
    return '\n'.join(lines)


def _enable_terminal_updates(stream):
    if not stream.isatty() or os.getenv('TERM') == 'dumb':
        return None
    if os.name != 'nt':
        return lambda: None

    import ctypes
    import msvcrt
    from ctypes import wintypes

    console = ctypes.WinDLL('kernel32')
    try:
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
    except (OSError, ValueError):
        return None
    mode = wintypes.DWORD()
    # ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING
    if not console.GetConsoleMode(handle, ctypes.byref(mode)) or not console.SetConsoleMode(handle, mode.value | 0x0005):
        return None
    return lambda: console.SetConsoleMode(handle, mode.value)


class PredictionDisplay:
    """Show the current reading and its candidates together in the terminal."""

    def __init__(self, stream):
        self.stream = stream
        self.restore_mode = _enable_terminal_updates(stream)
        self.last_screen = ''
        self.last_result = ''
        self.raw_reading = ''

    def update(self, text, words, status):
        reading = f'読み取り\n{text}' if text else '読み取り待ち'
        result = reading if text else ''
        if result and words is not None:
            result = f'{reading}\n\n{format_suggestions(words, self.stream.encoding)}'
        if self.restore_mode is None:
            if result and result != self.last_result:
                print(f'\n{result}', file=self.stream, flush=True)
        else:
            screen = '\n\n'.join(part for part in (result or reading, status, self.raw_reading) if part)
            if screen != self.last_screen:
                enter = '\x1b[?1049h' if not self.last_screen else ''
                self.stream.write(f'{enter}\x1b[H\x1b[J{screen}\n')
                self.stream.flush()
                self.last_screen = screen
        if result:
            self.last_result = result

    def inspect(self, text):
        if self.restore_mode is None:
            print(text, file=self.stream, flush=True)
        else:
            self.raw_reading = f'診断表示\n{text}'

    def close(self):
        if self.restore_mode is not None:
            if self.last_screen:
                self.stream.write('\x1b[?1049l')
                self.stream.flush()
            self.restore_mode()
            if self.last_result:
                print(self.last_result, file=self.stream, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', help='Text that has already been entered.')
    args = parser.parse_args()
    if not prediction_prefix(args.text):
        parser.error('Enter text without an uncertain braille cell (□).')
    try:
        predictor = WordPredictor()
        try:
            predictor.torch.set_num_threads(min(4, predictor.torch.get_num_threads()))
            print(format_suggestions(predictor.predict_for_display(args.text), sys.stdout.encoding))
        finally:
            predictor.close()
    except RuntimeError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
