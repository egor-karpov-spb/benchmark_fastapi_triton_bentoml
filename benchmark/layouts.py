import re

LAYOUTS = {"p1_t1": (1, 1), "p1_t4": (1, 4), "p2_t2": (2, 2), "p4_t1": (4, 1)}


def describe_layout(configuration, layout=None, batch_size=None, batch_latency=None):
    replicas, threads = LAYOUTS[layout or "p1_t1"]
    batched = configuration in ("triton_batch", "bentoml_batch")
    if not batched and (batch_size is not None or batch_latency is not None):
        raise ValueError("Batch controls require a batch configuration")
    if batch_size not in (None, 4, 8) or (batch_latency is not None and batch_latency <= 0):
        raise ValueError("Batch size must be 4 or 8 and the latency control must be positive")
    triton = configuration.startswith("triton")
    return {
        "layout": layout or "p1_t1",
        "replicas": replicas,
        "intra_op_threads": threads,
        "inter_op_threads": 1,
        "execution_mode": "sequential",
        "graph_optimization": "all",
        "spin_wait": "ORT defaults",
        "provider": "CPUExecutionProvider",
        "max_batch_size": (batch_size or 4) if batched else 1,
        "batch_latency": (batch_latency or (5000 if triton else 180)) if batched else None,
        "batch_latency_option": ("max_queue_delay_microseconds" if triton else "max_latency_ms") if batched else None,
    }


def render_override(root, directory, service, backend, runtime, client_cpus):
    service_overrides = {}
    if backend == "triton":
        batched = runtime["max_batch_size"] > 1
        template = "config_batch.pbtxt" if batched else "config.pbtxt"
        config = (root / "services" / "triton" / template).read_text(encoding="utf-8")
        replacements = {
            r"(kind: KIND_CPU count: )\d+": runtime["replicas"],
            r'("intra_op_thread_count" value: \{ string_value: ")\d+': runtime["intra_op_threads"],
        }
        if batched:
            replacements[r"(max_batch_size: )\d+"] = runtime["max_batch_size"]
            replacements[r"(max_queue_delay_microseconds: )\d+"] = runtime["batch_latency"]
        for pattern, value in replacements.items():
            config, count = re.subn(pattern, lambda match: match[1] + str(value), config)
            if count != 1:
                raise ValueError(f"Unexpected Triton model configuration: {pattern}")
        path = directory / "triton_config.pbtxt"
        with path.open("x", encoding="utf-8") as stream:
            stream.write(config)
        service_overrides["volumes"] = [{
            "type": "bind", "source": path.as_posix(), "target": "/models/resnet18/config.pbtxt",
            "read_only": True, "bind": {"create_host_path": False},
        }]
    else:
        service_overrides["environment"] = {"BENCH_ORT_THREADS": str(runtime["intra_op_threads"])}
        if backend == "fastapi":
            service_overrides["command"] = [
                "uvicorn", "services.fastapi.app:app", "--host", "0.0.0.0", "--port", "8000",
                "--workers", str(runtime["replicas"]), "--no-access-log",
            ]
        else:
            service_overrides["environment"].update({
                "BENCH_BENTO_WORKERS": str(runtime["replicas"]),
                "BENCH_BENTO_MAX_BATCH_SIZE": str(runtime["max_batch_size"]),
            })
            if runtime["batch_latency"] is not None:
                service_overrides["environment"]["BENCH_BENTO_MAX_LATENCY_MS"] = str(runtime["batch_latency"])
    return {"services": {service: service_overrides, "loadgen": {"cpus": client_cpus}}}
