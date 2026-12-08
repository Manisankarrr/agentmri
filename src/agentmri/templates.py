"""Chat templates for models whose stock template can't render tool-using runs."""

# Gemma 3's stock template rejects "tool" messages, drops tool_calls, and folds the
# system prompt into the first user turn. This one renders a plain chat exactly like
# the stock template, and adds Google's prompt-based function calling: tools are listed
# after the system prompt, calls are ```tool_code``` blocks, results are ```tool_output```
# blocks inside a user turn.
# A user turn is closed only when the next model turn opens, so appending a message never
# rewrites earlier tokens (span_map needs that) and consecutive user-side messages
# (system, user, tool results) share one turn, keeping Gemma's user/model alternation.
# The format is shown as a sketch that is not a callable line: 1B copied every callable example.
# function_name(arg="value") was copied outright; get_time(timezone="UTC") was the first call of
# 138/300 runs, leaked timezone= into weather calls, and took capital from 99/99 to 0/99 correct.
# With the sketch, 1B (CPU fp32, basic2) made 0 off-list calls and capital was 23/33 correct.
# "Do not define functions" targets 1B writing `def` bodies.
# shortcut: tool_call arguments must be a dict (HF convention), not an OpenAI JSON string.
GEMMA3_TOOLS = """{{- bos_token -}}
{%- set ns = namespace(open=false) -%}
{%- macro tools_block() -%}
{%- if tools -%}
You can call these functions. To call one, reply with a Python call in a tool_code block, \
in this form:
```tool_code
<tool_name>(<arg>=<value>)
```
Call only the functions listed below, with keyword arguments. Do not define functions.
The result comes back in a tool_output block.

Functions:
{% for t in tools %}{{ (t.function if t.function is defined else t) | tojson }}
{% endfor -%}
{%- endif -%}
{%- endmacro -%}
{%- for m in messages -%}
  {%- if m.role == 'assistant' -%}
    {%- if ns.open -%}{{ '<end_of_turn>\n' }}{%- endif -%}
    {%- set ns.open = false -%}
    {{- '<start_of_turn>model\n' + (m.content or '') | trim -}}
    {%- for c in m.tool_calls or [] -%}
      {%- set f = c.function if c.function is defined else c -%}
      {#- no newline before a call that opens the reply: "model\n" + "\n" would merge into one "\n\n" token -#}
      {{- ('\n' if (m.content or '') | trim or not loop.first else '') + '```tool_code\n' + f.name + '(' -}}
      {%- for k, v in (f.arguments or {}).items() -%}{{ k + '=' + v | tojson }}{{ ', ' if not loop.last }}{%- endfor -%}
      {{- ')\n```' -}}
    {%- endfor -%}
    {{- '<end_of_turn>\n' -}}
  {%- else -%}
    {%- if m.role == 'system' and not loop.first -%}
      {{ raise_exception('a system message must come first') }}
    {%- endif -%}
    {%- if ns.open -%}{{ '\n\n' }}{%- else -%}{{ '<start_of_turn>user\n' }}{%- endif -%}
    {%- if loop.first and m.role != 'system' and tools -%}{{ tools_block() + '\n' }}{%- endif -%}
    {%- if m.role == 'tool' -%}
      {{- '```tool_output\n' + (m.content or '') | trim + '\n```' -}}
    {%- else -%}
      {{- (m.content or '') | trim -}}
    {%- endif -%}
    {%- if m.role == 'system' and tools -%}{{ '\n\n' + tools_block() | trim }}{%- endif -%}
    {%- set ns.open = true -%}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
  {%- if ns.open -%}{{ '<end_of_turn>\n' }}{%- endif -%}
  {{- '<start_of_turn>model\n' -}}
{%- endif -%}
"""
