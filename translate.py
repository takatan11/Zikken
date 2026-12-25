"""Transcribe Japanese six-dot braille labels in reading order to kana."""


def _mask(dots):
    return sum(1 << (int(dot) - 1) for dot in dots)


_VOWELS = ('1', '12', '14', '124', '24')
_KANA = {
    _mask(vowel + consonant): kana
    for consonant, row in (
        ('', 'あいうえお'), ('6', 'かきくけこ'), ('56', 'さしすせそ'),
        ('35', 'たちつてと'), ('3', 'なにぬねの'), ('36', 'はひふへほ'),
        ('356', 'まみむめも'), ('5', 'らりるれろ'),
    )
    for vowel, kana in zip(_VOWELS, row)
}
_KANA.update({_mask(dots): kana for dots, kana in (
    ('34', 'や'), ('346', 'ゆ'), ('345', 'よ'), ('3', 'わ'), ('35', 'を'),
    ('356', 'ん'), ('2', 'っ'), ('25', 'ー'), ('56', '、'), ('256', '。'),
)})
_KANA[0] = ' '
_VOICED = dict(zip('かきくけこさしすせそたちつてとはひふへほ', 'がぎぐげござじずぜぞだぢづでどばびぶべぼ'))
_SEMIVOICED = dict(zip('はひふへほ', 'ぱぴぷぺぽ'))
_YOON = {kana: stem + ending for row, stem in (
    ('かくこ', 'き'), ('さすそ', 'し'), ('たつと', 'ち'), ('なぬの', 'に'),
    ('はふほ', 'ひ'), ('まむも', 'み'), ('らるろ', 'り'),
) for kana, ending in zip(row, 'ゃゅょ')}
_PREFIXES = {
    _mask('5'): _VOICED,
    _mask('6'): _SEMIVOICED,
    _mask('4'): _YOON,
    _mask('45'): {kana: _VOICED[text[0]] + text[1] for kana, text in _YOON.items() if text[0] in _VOICED},
    _mask('46'): {kana: _SEMIVOICED[text[0]] + text[1] for kana, text in _YOON.items() if text[0] in _SEMIVOICED},
}
_DIGITS = {_mask(dots): digit for dots, digit in zip(
    ('1', '12', '14', '145', '15', '124', '1245', '125', '24', '245'), '1234567890',
)}
_NUMBER_SIGN = _mask('3456')
_NUMBER_JOIN = _mask('36')
_NUMBER_PUNCTUATION = {_mask('2'): '.', _mask('3'): ','}
UNKNOWN = '□'


_CELLS_BY_KANA = {kana: (cell,) for cell, kana in _KANA.items()}
_CELLS_BY_KANA.update({
    kana: (prefix, _CELLS_BY_KANA[base][0])
    for prefix, forms in _PREFIXES.items()
    for base, kana in forms.items()
})


def kana_to_braille(kana):
    """Encode supported kana as Unicode braille in reading order."""
    cells = []
    index = 0
    while index < len(kana):
        part = kana[index:index + 2]
        if part not in _CELLS_BY_KANA:
            part = kana[index]
        dots = _CELLS_BY_KANA.get(part)
        if dots is None:
            return None
        cells.extend(chr(0x2800 + cell) for cell in dots)
        index += len(part)
    return ''.join(cells)


def translate_row(labels):
    """Read one row of six-bit labels. None marks an uncertain cell."""
    cells = [int(label[::-1], 2) if label is not None else None for label in labels]
    text = []
    number = False
    index = 0
    while index < len(cells):
        cell = cells[index]
        following = cells[index + 1] if index + 1 < len(cells) else None
        index += 1
        if number:
            if cell in _DIGITS:
                text.append(_DIGITS[cell])
                continue
            if cell in _NUMBER_PUNCTUATION and following in _DIGITS:
                text.append(_NUMBER_PUNCTUATION[cell])
                continue
            number = False
            if cell == _NUMBER_JOIN:
                continue
        if cell == _NUMBER_SIGN and following in _DIGITS:
            number = True
            continue
        if cell in _PREFIXES:
            kana = _PREFIXES[cell].get(_KANA.get(following))
            if kana is not None:
                text.append(kana)
                index += 1
                continue
        text.append(_KANA.get(cell, UNKNOWN))
    return ''.join(text).strip(' ')


def translate_rows(rows):
    """Remove outer blank rows while preserving spaces and line breaks inside text."""
    return '\n'.join(translate_row(row) for row in rows).strip('\n')
