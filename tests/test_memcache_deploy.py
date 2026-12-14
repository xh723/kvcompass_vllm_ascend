"""MemCache mode switches and launch arguments without starting services or modifying the host."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_completion_reservation import script

mmc = script("configure_memcache_storage")
LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "deploy_offload_kvcompass_030.sh"
TEXT = """\
# ock.mmc.local_service.storage.enabled = true
; ock.mmc.local_service.storage.enabled = false
ock.mmc.local_service.dram.size = 8GB
ock.mmc.local_service.max.dram.size = 1024GB
ock.mmc.local_service.protocol = host_shm
  ock.mmc.local_service.storage.enabled = false   # keep this
dir_store.base_path = /tmp/previous
"""


def test_memcache_switches_and_checks_readback_without_mutating_other_fields(tmp_path):
    config = tmp_path / "mmc-local.conf"
    raw = TEXT.replace("\n", "\r\n").encode()
    config.write_bytes(raw)
    with pytest.raises(ValueError, match="does not match"):
        mmc.configure(config, True)
    with pytest.raises(ValueError, match="RESTART_META"):
        mmc.configure(config, True, apply=True, reuse_meta=True)
    assert config.read_bytes() == raw
    settings = dict(memory="16", protocol="device_rdma", directory="/home/kvcache")
    mmc.configure(config, True, apply=True, **settings)
    mmc.configure(config, True, **settings)
    current = config.read_bytes()
    assert current == (
        raw.replace(b"8GB", b"16GB")
        .replace(b"host_shm", b"device_rdma")
        .replace(b"/tmp/previous", b"/home/kvcache")
        .replace(b"false   #", b"true   #")
    )
    mmc.configure(config, False, apply=True, directory="/tmp/unused")
    assert config.read_bytes() == current.replace(b"true   #", b"false   #")
    mmc.configure(config, True, apply=True, **settings)
    assert config.read_bytes() == current


@pytest.mark.parametrize(
    "bad",
    [
        TEXT.replace("enabled = false   #", "enabled = invalid   #"),
        TEXT.replace("enabled = false   #", "enabled.extra = false   #"),
        TEXT + mmc.STORAGE + "=true\n",
        TEXT + "ock.mmc.local_service.dir_store.base_path=/tmp/test\n",
        TEXT.replace("dir_store.base_path", "#dir_store.base_path"),
        TEXT + "ubsio.disk.path = /dev/example\n",
    ],
)
def test_memcache_rejects_ambiguous_or_non_dirstore_configs_before_mutation(tmp_path, bad):
    path = tmp_path / "mmc-local.conf"
    path.write_bytes(bad.encode())
    with pytest.raises(ValueError):
        mmc.configure(path, True, apply=True, memory="16", protocol="device_rdma", directory="/home/cache")
    assert path.read_bytes() == bad.encode()


def test_memcache_disabled_needs_no_dirstore_and_unsafe_values_do_not_change_config():
    disabled = mmc.STORAGE + "=false\n"
    assert mmc.render(disabled, False) == disabled
    for value in ("/", "/home", "/home/../etc", "path", "/tmp/x\nextra=true", "/var/cache#ignored"):
        with pytest.raises(ValueError, match="KV_DIR"):
            mmc.render(TEXT, True, directory=value)


def test_deploy_flags_and_model_overrides():
    bash = shutil.which("bash")
    if os.name == "nt" and Path(r"C:\Program Files\Git\bin\bash.exe").is_file():
        bash = r"C:\Program Files\Git\bin\bash.exe"
    if not bash:
        pytest.skip("requires Bash to check launch arguments")
    script_text = LAUNCHER.read_text(encoding="utf-8")
    subprocess.run([bash, "-n"], input=script_text, text=True, check=True)
    # Isolate only argument construction. No source, system calls, service startup or file operations.
    flags = script_text[
        script_text.index('RESTART_META="') : script_text.index(
            "# --------", script_text.index('RESTART_META="')
        )
    ]
    checks = script_text[script_text.index('[[ "${MMC_STORAGE_ENABLED}"') : script_text.index('[ -f "$')]
    options = script_text[script_text.index("if [[ ! -v HF_OVERRIDES") : script_text.index('log "启动 vLLM')]
    body = (
        "set -e\ndie(){ exit 42; }\n"
        + flags
        + checks
        + options
        + '\nprintf "%s\\n" "$MMC_STORAGE_ENABLED" "$KVCOMPASS_ENGINE_STATE_SSD" '
        + '"$COMPILATION_CONFIG" "${model_args[@]}"\n'
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("KVCOMPASS_", "MMC_", "COMPILATION_", "HF_", "SPECULATIVE_", "RESTART_"))
    }

    def run(**kwargs):
        return subprocess.run(
            [bash],
            input=body,
            capture_output=True,
            encoding="utf-8",
            env={**env, **kwargs},
        )

    default = run()
    assert default.returncode == 0, default.stderr
    args = default.stdout.splitlines()
    assert args[:2] == ["1", "1"]
    assert json.loads(args[2])["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert json.loads(args[4])["text_config"]["rope_parameters"]["rope_type"] == "yarn"
    assert json.loads(args[6])["num_speculative_tokens"] == 3
    config = '{"cudagraph_capture_sizes": [1, 2]}'
    alt = run(MMC_STORAGE_ENABLED="0", HF_OVERRIDES="", SPECULATIVE_CONFIG="", COMPILATION_CONFIG=config)
    assert alt.returncode == 0 and alt.stdout.splitlines() == ["0", "0", config]
    assert run(MMC_STORAGE_ENABLED="0", KVCOMPASS_ENGINE_STATE_SSD="1").returncode == 42
    assert run(MMC_STORAGE_ENABLED="1", KVCOMPASS_ENGINE_STATE_SSD="0").returncode == 42
    assert run(MMC_STORAGE_ENABLED="invalid").returncode == 42
    assert run(KVCOMPASS_ENGINE_STATE_OFFLOAD_TIERS="0", KVCOMPASS_ENGINE_STATE_SSD="0").returncode == 0
