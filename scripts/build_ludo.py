"""Compatibility entry point; the installed CLI also works without a source checkout."""

from kvcompass_ascend.build_native_cli import build, compile_flags, main, verify_bundle  # noqa: F401

if __name__ == "__main__":
    main()
