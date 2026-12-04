<p align="center"><img src="ui/qwernel-logo.png" width="160" alt="Qwernel"></p>

<h1 align="center">Qwernel</h1>
<p align="center"><b>QWERTY + kernel.</b> A private AI that runs entirely on your Mac: no cloud, no account, no data leaving the machine.</p>

Qwernel streams 26B–80B mixture-of-experts models from the SSD so they run on a **24 GB Apple Silicon Mac with zero swap**, and wraps them in a fast chat app that can actually do things: write and run code, use your Mac, build 3D models, design circuits and flash microcontrollers.

## What it does

- **Chat with 10 local models**, named after hardware boards: Mainframe (Qwen3-Next 80B), Jetson (Qwen 3.6 35B), Coder (a trimmed Qwen3-Coder 30B), Raspberry Pi 5 (Gemma 4 26B), Breadboard (electronics), ESP32-S3, Pico, DeepSeek R1, Arduino Nano and ATtiny. Auto picks the right one per message.
- **Compare models**: send one question to up to 4 models and flip between their answers in tabs.
- **Code Studio**: models write files you can watch appear live, run them, and preview web pages and games in a built-in artifact panel with versions and next-step suggestions.
- **Uses your Mac**: clicks buttons by name through the Accessibility tree (exact, and your pointer doesn't move), types, opens apps, and drives your real Safari, Chrome or Edge with your logins (with your approval for every click; it asks you to sign in yourself).
- **Terminal**: runs shell commands (brew, pip, git) after you approve each one.
- **Breadboard**: an electronics engineer with 72 built-in parts, your own custom parts, board pin maps and speed settings, calculators, ready-made board tests, and arduino-cli compile + flash.
- **3D modelling**: OpenSCAD for exact printable parts and Blender for organic shapes, with size, volume, watertightness and printer-bed fit, in a live 3D viewer.
- **Works offline**: an offline Wikipedia knowledge base, local voice, and every tool that doesn't need the internet.
- **Calm, capable agents**: models plan with a live checklist, keep notes, ask you clear multiple-choice questions when they need a decision, remember lasting facts in a memory file you can edit, and get nudged back to work if they stop after saying "on it".
- **A desktop pet**: a little circuit-board chip bot in the corner that shows what Qwernel is doing and opens a mini chat when clicked.

## How it fits big models in 24 GB

- **SSD expert streaming**: only the experts a word needs are read from the SSD, with the hottest kept in RAM.
- **A RAM feedback loop** grows the in-RAM cache while macOS isn't swapping and backs off at the first sign of swap, with a hard ceiling.
- **Pinned weights**: a 1-second keep-alive keeps the model wired so macOS never compresses or swaps it.
- **Saved prompt snapshots**: the system prompt's KV cache is saved to disk, so cold starts take seconds, not tens of seconds.

## Requirements

Apple Silicon Mac (built on an M5 with 24 GB), macOS 14+, LM Studio's MLX runtime, and the model files (see the `models` release).

## Status

A personal project that is used every day. Expect rough edges. Issues and ideas are welcome.
