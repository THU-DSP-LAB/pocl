#!/usr/bin/env python3
"""Generate the typed-result opcode ranges from a Khronos SPIR-V core grammar."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def ranges(opcodes):
    first = last = None
    for opcode in sorted(opcodes):
        if last is not None and opcode != last + 1:
            yield first, last
            first = None
        if first is None:
            first = opcode
        last = opcode
    if last is not None:
        yield first, last


def generate(grammar):
    raw = grammar.read_bytes()
    data = json.loads(raw)
    typed = {
        instruction['opcode'] for instruction in data['instructions']
        if [operand['kind'] for operand in instruction.get('operands', ())[:2]]
        == ['IdResultType', 'IdResult']
    }
    version = f"{data['major_version']}.{data['minor_version']} revision {data['revision']}"
    return (
        f'// Generated from the Khronos SPIR-V {version} core grammar.\n'
        f'// Grammar SHA-256 {sha256(raw).hexdigest()}\n'
        '// Regenerate with tools/scripts/generate_spirv_result_ranges.py.\n'
        + ''.join(f'    {{{first}, {last}}},\n' for first, last in ranges(typed))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grammar', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    options.output.write_text(generate(options.grammar), encoding='utf-8')


if __name__ == '__main__':
    main()
