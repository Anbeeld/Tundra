# Security Policy

## Reporting a Vulnerability

If you find a security issue in Tundra (such as server exposure, DNS rebinding, authentication bypass, path traversal, or memory corruption when loading untrusted model files), please report it privately through [GitHub Security Advisories](https://github.com/alesha-pro/Tundra/security/advisories/new).

Please do not open a public issue with exploit details before a fix is ready.

## Supported Versions

Security fixes are applied to the `main` branch and the latest release on [alesha-pro/Tundra Releases](https://github.com/alesha-pro/Tundra/releases).

## Security Model Notes

- **Localhost by default:** `bin/tundra serve` binds to `127.0.0.1` by default so only local processes can reach the WebUI and `/v1` API.
- **Host & Origin validation:** The built-in server validates `Host` and `Origin` headers to protect local sessions against DNS rebinding and cross-site requests from browser tabs.
- **Remote / LAN exposure:** If you bind to `0.0.0.0` or expose the server beyond localhost, protect it with an API key and/or firewall rules.
- **Release verification:** Official Linux and Windows archives published under [alesha-pro/Tundra Releases](https://github.com/alesha-pro/Tundra/releases) ship with `SHA256SUMS`. Always verify archive checksums before running downloaded binaries, or build from source following [downstream/docs/BUILDING.md](../downstream/docs/BUILDING.md).
- **Untrusted weights & adapters:** Treat third-party `.gguf`, `.safetensors`, and `--cvec` files from unknown sources as untrusted input.

Tundra has not undergone an independent third-party security audit.
