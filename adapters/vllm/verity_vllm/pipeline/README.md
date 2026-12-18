# verity_vllm.pipeline

The adapter's top layer: the serving plugins vLLM loads by name (`epoch_plugin`, `cut_plugin`, `carried_pool`), which
record an epoch while vLLM serves; the boundary rows they commit; the advice; and the command line, `verity-vllm`
(`cli`), whose `COMMANDS` maps each command to its module.

## Try it

~~~sh
uv run verity-vllm --help
~~~

This lists every command with a line on what it does, and needs no GPU. Serving needs one.
