from verity_config.settings import WHERE, Registry, Setting

REGISTRY = Registry(__file__, (),
    Setting("RESEARCH_MACHINE", str, None, WHERE, "the registered machine `research run --on` launched the run onto, "
            "whose [properties] the launch put in RESEARCH_RUN_DIR/inputs/<name>.toml "
            "(verity_measure.hardware.machine_properties' default)"))
