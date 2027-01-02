# Install Blood LLM locally

This is a source-built, noncommercial research release. The small CPU demo uses no downloaded model, GPU, Python or PyTorch. The source archive does not include a compiler or vendor runtime.

## Windows x64 Quickstart

Install prerequisites once: official Blood 0.0.26 with its standard store, Clang/LLD (tested 19.1.5), Visual Studio 2022 x64 C++ build tools and Windows SDK, and PowerShell 7. Open **x64 Developer PowerShell**. Make `blood.exe` and `clang.exe` available in that session. Run from the extracted source folder:

```powershell
.\Install.ps1
```

This checks every file in SHA256SUMS.txt, builds the native CPU engine offline, trains on the tiny included synthetic text for two steps, reloads its checkpoint and verifies a five-byte continuation. Only after that smoke test succeeds is the version selected. InstallRoot defaults to `$HOME\.blood-llm`; no administrator permissions, persistent PATH modification, machine policy change or automatic network update. If tools are not on PATH:

```powershell
.\Install.ps1 -BloodExe '<path-to-blood.exe>' -ClangExe '<path-to-clang.exe>' -StdStore '<path-to-std-store>'
```

Preinstalled tools are prerequisites, not part of this download. Optional `-ExpectedManifestSha256` checks the manifest itself against the published value. For download authenticity, verify the source ZIP against the SHA-256 in its official release before running a script.

## Upgrade or rollback

Download a new source release ZIP and copy the SHA-256 from that release. In the existing installation's source folder (or an extracted release), run:

```powershell
.\Update.ps1 -Archive '<downloaded-source.zip>' -Sha256 '<published-64-hex-digest>'
```

The updater verifies the ZIP first, rejects unsafe or oversized entries, builds and smoke-tests the new version in a new directory, then switches the active version marker. Existing releases and their executables remain intact. Repeating an already installed, identical release verifies it without replacing it. A new version with a different manifest must have a new version identifier. A failed validation or build leaves the previous active version unchanged. Source staging is retained for audit; no user model, checkpoint, or result is removed.

```powershell
.\Install.ps1 -Rollback
```

Rollback verifies the previous executable hash before switching. Use the same `-InstallRoot` if you chose a custom directory. No internet access is needed for rollback. Use the explicit path shown by the installer to run the engine; the active version is in current.json.

## Optional real-model GPU research

See [Qwen evidence](research/qwen/BENCHMARK-EVIDENCE.md) and [1.5B source reproducer](research/qwen/qwen25-15b/V968-reproducer/README.md). Original weights and compatible NVIDIA runtime must be obtained separately under their licenses. GPU benchmarks are not part of the CPU installation. Linux isolated research builds are documented there; this Windows quickstart is not a universal Linux/macOS installer.

See [BUILD.md](BUILD.md) for existing Windows build targets and [LIMITATIONS.md](LIMITATIONS.md).
For real-model tests, [materialize the local fixtures](research/qwen/README.md) using exact original model files. No binary model metadata is included in the source release.
