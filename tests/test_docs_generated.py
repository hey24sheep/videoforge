"""docs/cli.md and docs/mcp-tools.md are generated (tools/gen_docs.py). These fail when a command, sub-command,
option or MCP tool / parameter is missing from them: run `python tools/gen_docs.py` and commit the result."""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import gen_docs  # noqa: E402


def _section(md, title):
    m = re.search(rf'^#+ {re.escape(title)}\n(.*?)(?=^#+ |\Z)', md, re.M | re.S)
    return m.group(1) if m else None


def test_cli_reference_lists_every_command_subcommand_and_option():
    md = open(os.path.join(ROOT, 'docs', 'cli.md'), encoding='utf-8').read()
    from vf import ui
    missing = []
    for cmd in ui.COMMANDS:
        for args, text in gen_docs.tree([cmd]):
            title = 'vf ' + ' '.join(args)
            sec = _section(md, title)
            if sec is None:
                missing.append(f'{title}: no section')
                continue
            opts = set(re.findall(r'(?<![\w-])(--[a-z][\w-]*)', text))
            missing += [f'{title}: {o}' for o in sorted(opts) if o not in sec]
    assert not missing, 'docs/cli.md is out of date (python tools/gen_docs.py):\n' + '\n'.join(missing)


def test_mcp_reference_lists_every_tool_and_parameter():
    md = open(os.path.join(ROOT, 'docs', 'mcp-tools.md'), encoding='utf-8').read()
    tools = gen_docs.mcp_tools()
    assert len(tools) > 20
    missing = []
    for name, _, params, _ in tools:
        sec = _section(md, name)
        if sec is None:
            missing.append(f'{name}: no section')
            continue
        missing += [f'{name}: {p}' for p, _, _ in params if f'`{p}`' not in sec]
    assert not missing, 'docs/mcp-tools.md is out of date (python tools/gen_docs.py):\n' + '\n'.join(missing)


def test_the_checks_catch_a_missing_option(tmp_path):
    md = open(os.path.join(ROOT, 'docs', 'cli.md'), encoding='utf-8').read()
    sec = _section(md, 'vf build')
    assert sec and '--formats' in sec and '--allow-encode' in sec
    assert _section(md.replace('--allow-encode', '--allow-xx'), 'vf build').count('--allow-encode') == 0
