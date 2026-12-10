# Optional input audio

Put two short WAV clips here for the Milestone 4 demo, for example `first.wav`
and `second.wav`. Use audio you have permission to use.

- Both files must have the same sampling rate.
- Supported: mono/stereo uncompressed integer PCM, 8/16/24/32 bits.
- Unsupported: float WAV, compressed audio, and more than two channels.
- Default carrier settings work at 16 kHz or higher; see the project README
  for configuration and explicit stereo/length policies.

No recordings are required: `uv run python experiments/milestone4.py` generates
two synthetic note sequences when no input paths are given.
