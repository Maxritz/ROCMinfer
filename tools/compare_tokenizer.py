#!/usr/bin/env python3
"""Differential check of rocminfer_tokenize against llama.cpp's llama-tokenize.

Both tools receive the text on stdin as exact UTF-8 bytes, so no Windows code
page can mangle it, and the token id lists are compared element by element.
The corpus covers the GPT-2 family split (contractions, letter/number/symbol
runs, whitespace attachment) plus Unicode scripts and classes; --fuzz adds
seeded random strings over an alphabet of interesting code points.

Usage:
    python tools/compare_tokenizer.py <model.gguf> <rocminfer_tokenize.exe> <llama-tokenize.exe> [--fuzz N]
"""

import argparse
import random
import subprocess
import sys

CORPUS = [
    'Hello world',
    ' The quick brown fox jumps over the lazy dog.',
    "don't we'll it's I've you're",
    'DON\'T WE\'LL I\'M THEY\'RE',
    '1234567890 3.14159 -42',
    'a  b   c    d',
    'punctuation!! ?? ;; :: -- () [] {} <>',
    'mixed123abc456def',
    'code: if (x == 1) { return y[0]; }',
    'trailing spaces   ',
    '   leading spaces',
    'Tabs\tand\ttext',
    'CAPS and lower',
    'x',
    # Scripts and Unicode classes.
    'unicode: café naïve 日本語',
    '日本語のテキストを分割する',
    '中文字符测试，标点。',
    '한국어 텍스트',
    'Ünïcödé àccénts: çà et là',
    'e\u0301 combining marks a\u0308o\u0308',
    'Привет, мир! Ёжик',
    'مرحبا بالعالم ١٢٣',
    'עברית 123',
    'Devana\u0301gari\u0304: हिन्दी',
    'ไทย ภาษา 123',
    'digits: 0123456789 ١٢٣ ४५६ ৭৮৯',
    'emoji 😀 🚀 end',
    'emoji clusters 👍🏽 👨‍👩‍👧',
    'mixed ЖЖ abc 日本 123 !!! 😀',
    'math symbols ∑ ∫ ≠ ∞',
    'fullwidth ＡＢＣ１２３',
    'superscript numbers ¹²³',
    'nul-ish control \x01\x02 text',
    'combining only \u0301\u0308\u0303',
    'zero width \u200b\u200d text',
    # Structural edges of the llama-bpe splitter.
    'a \n b', 'a\r\nb', '  \n  ', 'a\n\n', '\n\na', 'a \t b', 'a\u00a0b', 'a\u2003\u2003b',
    'a\u3000b', ' \t\n\r ', 'x\r\ny\r\n', 'a\n b', '\t\t\t', '\r\n\r\n', 'a \r\n \r\n b',
    '1234', '12345', '123456', '١٢٣٤', '1a', 'a1', '12ab34', '1 23 456 7890', '0x1234',
    '3.14159', '-42', '+7', '1४2',
    '-ish', '!word', ' abc', '\tabc', '.5', '-.5', '"quoted"', '((x))', 'a-b-c', 'x-y',
    '--flag', 'a--b', '! !', '! !a', ' !a',
    '\'\'s', '\'S', "a's", "a'S", 'don\u2019t',
    'e\u0301 x', ' \u0301a', '\u0301 a', '😀a', '😀 a', 'a😀b', 'a\u200bb',
    '४ a', ' a४', 'a४',
    '\x00', 'a\x00b', '\x00\x01\x02 text',
]

FUZZ_ALPHABET = list('abcdefghij XYZ019.,!?_-\'"()[]{}') + [
    ' ', ' ', ' ', '\t', '\n', '\r', '\u00a0', '\u2003',
    '\u00e9', '\u00dc', '\u0301', '\u65e5', '\u672c', '\u306e', '\uac00', '\u0416',
    '\u0645', '\u0661', '\u096a', '\u0939', '\u0e44', '\u05e2', '\U0001F600', '\U0001F44D',
    '\u200b', '\u200d', '\uff11', '\u00b9', '\u2211', '\u3000', '\u2028',
]


def fuzz_cases(count, seed=20261224):
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        length = rng.choice([1, 1, 2, 3, 5, 8, 13, 21])
        cases.append(''.join(rng.choice(FUZZ_ALPHABET) for _ in range(length)))
    return cases


def parse_ids(output, marker):
    start = output.rfind(marker)
    if start < 0:
        return None
    end = output.find(']', start)
    body = output[start + len(marker):end].strip()
    return [int(x) for x in body.split(',')] if body else []


def ours_ids(exe, model, text):
    out = subprocess.run([exe, model], input=text.encode('utf-8'), capture_output=True)
    line = out.stdout.decode('utf-8', 'replace')
    start = line.find('ids=')
    if start < 0:
        raise SystemExit(f'rocminfer_tokenize failed: {out.stderr.decode("utf-8", "replace")}')
    body = line[start + 4:].split(' ')[0].strip()
    return [int(x) for x in body.split(',')] if body else []


def llama_ids(exe, model, text):
    out = subprocess.run([exe, '-m', model, '--stdin', '--ids', '--no-bos'],
                         input=text.encode('utf-8'), capture_output=True)
    ids = parse_ids(out.stdout.decode('utf-8', 'replace'), '[')
    if ids is None:
        raise SystemExit(f'llama-tokenize failed: {out.stderr.decode("utf-8", "replace")}')
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('model', help='GGUF model with the tokenizer under test')
    parser.add_argument('ours', help='path to rocminfer_tokenize[.exe]')
    parser.add_argument('llama', help='path to llama-tokenize[.exe]')
    parser.add_argument('--fuzz', type=int, default=0, help='number of seeded random cases')
    args = parser.parse_args()

    cases = CORPUS + fuzz_cases(args.fuzz)
    npass = nfail = 0
    for text in cases:
        a = ours_ids(args.ours, args.model, text)
        b = llama_ids(args.llama, args.model, text)
        if a == b:
            npass += 1
        else:
            nfail += 1
            print(f'FAIL  {ascii(text)}\n      ours  {a}\n      llama {b}')
    print(f'exact-match: {npass} pass, {nfail} fail')
    return 0 if nfail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
